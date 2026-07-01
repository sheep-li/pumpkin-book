import argparse
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.metrics import mean_squared_error

def detect_time_column(df):
    """Detects the time column in a pandas DataFrame."""
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    time_headers = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if any(th in str(col).lower() for th in time_headers):
            try:
                pd.to_datetime(df[col].head(10))
                return col
            except (ValueError, TypeError):
                pass

    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
             try:
                 pd.to_datetime(df[col].head(10))
                 return col
             except (ValueError, TypeError):
                 pass
    return None

def align_data(lab_df, rt_df, lab_time_col, rt_time_col):
    """Aligns lab data and real-time data using merge_asof."""
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Check for missing values in non-time columns of rt_df and handle if needed. Simple ffill/bfill
    rt_df = rt_df.ffill().bfill()

    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]

    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Resolve rt cols in merged df
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]

    # Drop rows where we couldn't match any RT data
    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    return merged_df, rt_cols_in_merged

def select_features(df, target_col, feature_cols):
    """Selects features based on Pearson correlation."""
    correlations = df[feature_cols].corrwith(df[target_col])
    # Select features with correlation > 0.1 or < -0.1 as a basic threshold, or just take top K.
    # We will take all valid ones that have some correlation.
    correlations = correlations.dropna()
    selected_features = correlations[abs(correlations) > 0.1].index.tolist()
    if not selected_features:
        selected_features = feature_cols # fallback
    return selected_features

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out

def create_sequences(X, y, seq_length):
    xs = []
    ys = []
    for i in range(len(X) - seq_length + 1):
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length - 1])
    return np.array(xs), np.array(ys)

def train_lstm(X_train, y_train, X_val, y_val, seq_length=5, epochs=100, lr=0.01):
    X_train_seq, y_train_seq = create_sequences(X_train, y_train, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val, y_val, seq_length)

    X_train_t = torch.tensor(X_train_seq, dtype=torch.float32)
    y_train_t = torch.tensor(y_train_seq, dtype=torch.float32)
    X_val_t = torch.tensor(X_val_seq, dtype=torch.float32)
    y_val_t = torch.tensor(y_val_seq, dtype=torch.float32)

    model = LSTMModel(input_size=X_train.shape[1], hidden_size=32, num_layers=1)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float('inf')
    best_model = None
    patience = 10
    epochs_no_improve = 0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train_t)
        loss = criterion(outputs.view(-1), y_train_t.view(-1))
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_t)
            val_loss = criterion(val_outputs.view(-1), y_val_t.view(-1)).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve == patience:
                break

    model.load_state_dict(best_model)
    return model

def main():
    parser = argparse.ArgumentParser(description="Soft Sensor Pipeline")
    parser.add_argument('lab_data', help="Path to laboratory data file (.xlsx)")
    parser.add_argument('rt_data', help="Path to real-time data file (.xlsx)")
    parser.add_argument('-o', '--output', required=True, help="Path to output file (.xlsx)")
    args = parser.parse_args()

    # 1. Load data
    lab_df = pd.read_excel(args.lab_data)
    rt_df = pd.read_excel(args.rt_data)

    # 2. Detect time columns
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    if not lab_time_col or not rt_time_col:
        raise ValueError("Could not detect time column in one or both datasets.")

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Determine target variable (first numeric column after time in lab_df)
    target_col = None
    for col in lab_df.columns:
        if col != lab_time_col and pd.api.types.is_numeric_dtype(lab_df[col]):
            target_col = col
            break

    if not target_col:
        raise ValueError("Could not detect numeric target column in laboratory data.")

    # 3. Align data
    merged_df, rt_feature_cols = align_data(lab_df, rt_df, lab_time_col, rt_time_col)

    # 4. Feature Selection
    selected_features = select_features(merged_df, target_col, rt_feature_cols)

    X = merged_df[selected_features].values
    y = merged_df[target_col].values
    time_index = merged_df[lab_time_col].values

    # 5. Data Splitting (70% train, 15% val, 15% test)
    n = len(X)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    time_test = time_index[val_end:]

    # PredefinedSplit for GridSearchCV
    # -1 for train, 0 for val
    test_fold = np.concatenate([
        np.full(len(X_train), -1),
        np.full(len(X_val), 0)
    ])
    ps = PredefinedSplit(test_fold)

    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))

    # 6. SVR
    svr_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_params = {'svr__C': [0.1, 1, 10], 'svr__gamma': ['scale', 'auto']}
    # Fallback to 3-fold CV if validation set is too small/empty
    cv_method = ps if len(X_val) > 0 else 3

    svr_grid = GridSearchCV(svr_pipe, svr_params, cv=cv_method, scoring='neg_mean_squared_error')
    svr_grid.fit(X_train_val, y_train_val)
    svr_best = svr_grid.best_estimator_
    svr_preds = svr_best.predict(X_test)

    # 7. PLS
    max_comp = min(X_train_val.shape[1], X_train_val.shape[0])
    pls_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    pls_params = {'pls__n_components': range(1, max(2, max_comp + 1))}
    pls_grid = GridSearchCV(pls_pipe, pls_params, cv=cv_method, scoring='neg_mean_squared_error')
    pls_grid.fit(X_train_val, y_train_val)
    pls_best = pls_grid.best_estimator_
    pls_preds = pls_best.predict(X_test).flatten()

    # 8. PyTorch LSTM
    seq_length = min(5, len(X_train) - 1)
    if seq_length < 1:
         seq_length = 1

    lstm_scaler = StandardScaler()
    X_train_scaled = lstm_scaler.fit_transform(X_train)
    X_val_scaled = lstm_scaler.transform(X_val)
    X_test_scaled = lstm_scaler.transform(X_test)

    if seq_length > 1 and len(X_train) > seq_length:
        lstm_model = train_lstm(X_train_scaled, y_train, X_val_scaled, y_val, seq_length=seq_length)
        X_test_seq, _ = create_sequences(X_test_scaled, y_test, seq_length)

        lstm_model.eval()
        with torch.no_grad():
            X_test_t = torch.tensor(X_test_seq, dtype=torch.float32)
            lstm_preds_raw = lstm_model(X_test_t).view(-1).numpy()

        # Pad with NaNs for lost sequence lengths
        pad = np.full(seq_length - 1, np.nan)
        lstm_preds = np.concatenate((pad, lstm_preds_raw))
    else:
        # Fallback if not enough data for sequence
        lstm_preds = np.full(len(y_test), np.nan)

    # 9. Metrics Calculation
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    valid_lstm_idx = ~np.isnan(lstm_preds)
    if np.any(valid_lstm_idx):
         lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
         lstm_rmse = np.nan

    # 10. Output results
    pred_df = pd.DataFrame({
        'Timestamp': time_test,
        'True_Target': y_test,
        'SVR_Pred': svr_preds,
        'PLS_Pred': pls_preds,
        'LSTM_Pred': lstm_preds
    })

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output) as writer:
        pred_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Pipeline finished. Output saved to {args.output}")

if __name__ == "__main__":
    main()
