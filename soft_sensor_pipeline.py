import argparse
import pandas as pd
import numpy as np
import copy
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
import torch.optim as optim

def detect_time_column(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        col_lower = str(col).lower()
        if any(name in col_lower for name in common_names):
            try:
                pd.to_datetime(df[col].iloc[:10])
                return col
            except Exception:
                pass
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            try:
                pd.to_datetime(df[col].iloc[:10])
                return col
            except Exception:
                pass
    raise ValueError("Could not detect time column.")

class SimpleLSTM(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(SimpleLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def create_sequences(data_x, data_y, seq_length):
    xs = []
    ys = []
    for i in range(len(data_x) - seq_length + 1):
        xs.append(data_x[i:(i + seq_length)])
        ys.append(data_y[i + seq_length - 1])
    return np.array(xs), np.array(ys)

def train_eval_lstm(X_train, y_train, X_val, y_val, seq_length, hidden_size, lr, epochs=50):
    if len(X_train) < seq_length or len(X_val) < seq_length:
        return float('inf'), None, None

    X_train_seq, y_train_seq = create_sequences(X_train, y_train, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val, y_val, seq_length)

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    # Fit scaler on flattened train data and transform
    X_train_seq_flat = X_train_seq.reshape(-1, X_train_seq.shape[-1])
    X_train_seq_scaled = scaler_X.fit_transform(X_train_seq_flat).reshape(X_train_seq.shape)

    X_val_seq_flat = X_val_seq.reshape(-1, X_val_seq.shape[-1])
    X_val_seq_scaled = scaler_X.transform(X_val_seq_flat).reshape(X_val_seq.shape)

    y_train_seq_scaled = scaler_y.fit_transform(y_train_seq.reshape(-1, 1)).flatten()
    y_val_seq_scaled = scaler_y.transform(y_val_seq.reshape(-1, 1)).flatten()

    X_train_t = torch.tensor(X_train_seq_scaled, dtype=torch.float32)
    y_train_t = torch.tensor(y_train_seq_scaled, dtype=torch.float32)
    X_val_t = torch.tensor(X_val_seq_scaled, dtype=torch.float32)
    y_val_t = torch.tensor(y_val_seq_scaled, dtype=torch.float32)

    model = SimpleLSTM(input_size=X_train.shape[1], hidden_size=hidden_size)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float('inf')
    best_model_state = None

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train_t).view(-1)
        loss = criterion(outputs, y_train_t.view(-1))
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_t).view(-1)
            val_loss = criterion(val_outputs, y_val_t.view(-1)).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_model_state)
    return best_val_loss, model, (scaler_X, scaler_y)

def main():
    parser = argparse.ArgumentParser(description="Soft Sensor Pipeline")
    parser.add_argument("lab_data", help="Laboratory data file (xlsx)")
    parser.add_argument("rt_data", help="Real-time data file (xlsx)")
    parser.add_argument("-o", "--output", default="output.xlsx", help="Output file (xlsx)")
    args = parser.parse_args()

    # Load data
    lab_df = pd.read_excel(args.lab_data)
    rt_df = pd.read_excel(args.rt_data)

    # Detect time columns
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    # Clean and sort
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(rt_time_col)

    # Merge
    merged_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='backward', suffixes=('', '_rt'))

    # Drop unmatched rows correctly
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns else c for c in rt_cols_to_check]
    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    # Assume target is the first numeric column from lab_df not being the time col
    numeric_lab_cols = [c for c in lab_df.columns if pd.api.types.is_numeric_dtype(lab_df[c]) and c != lab_time_col]
    if not numeric_lab_cols:
        raise ValueError("No numeric target variable found in lab data.")
    target_col = numeric_lab_cols[0]

    # Clean data (fill NaNs)
    merged_df = merged_df.ffill().bfill()
    merged_df = merged_df.dropna(subset=[target_col]) # target must be present

    if len(merged_df) < 10:
        raise ValueError("Not enough matched data.")

    # Split: 70% train, 15% val, 15% test
    n = len(merged_df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = merged_df.iloc[:train_end]
    val_df = merged_df.iloc[train_end:val_end]
    test_df = merged_df.iloc[val_end:]

    # Feature selection based on training set Pearson correlation
    numeric_train_df = train_df.select_dtypes(include=[np.number])
    correlations = numeric_train_df.corr()[target_col].abs()
    # Select features > 0.1, exclude target itself
    selected_features = correlations[(correlations > 0.1) & (correlations.index != target_col)].index.tolist()

    if not selected_features:
        # Fallback if no features > 0.1
        selected_features = correlations[correlations.index != target_col].sort_values(ascending=False).head(5).index.tolist()

    print(f"Selected features: {selected_features}")

    # Prepare datasets for SVR/PLS
    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    # Predefined split for GridSearch
    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))
    test_fold = np.concatenate((np.full(len(X_train), -1), np.zeros(len(X_val))))
    ps = PredefinedSplit(test_fold)

    cv_strategy = ps if len(X_val) > 0 else 3 # Fallback

    # SVR optimization
    svr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto', 0.1, 0.01]
    }
    svr_grid = GridSearchCV(svr_pipeline, svr_param_grid, cv=cv_strategy, scoring='neg_root_mean_squared_error')
    svr_grid.fit(X_train_val, y_train_val)
    svr_best = svr_grid.best_estimator_

    # PLS optimization
    pls_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    max_components = min(X_train_val.shape[1], X_train_val.shape[0])
    pls_param_grid = {
        'pls__n_components': range(1, min(10, max_components + 1))
    }
    pls_grid = GridSearchCV(pls_pipeline, pls_param_grid, cv=cv_strategy, scoring='neg_root_mean_squared_error')
    pls_grid.fit(X_train_val, y_train_val)
    pls_best = pls_grid.best_estimator_

    # LSTM optimization
    lstm_params = {
        'seq_length': [3, 5],
        'hidden_size': [16, 32],
        'lr': [0.01, 0.001]
    }
    best_lstm_loss = float('inf')
    best_lstm_model = None
    best_lstm_scalers = None
    best_seq_length = 3

    for seq_len in lstm_params['seq_length']:
        for hidden in lstm_params['hidden_size']:
            for lr in lstm_params['lr']:
                val_loss, model, scalers = train_eval_lstm(X_train, y_train, X_val, y_val, seq_len, hidden, lr)
                if val_loss < best_lstm_loss:
                    best_lstm_loss = val_loss
                    best_lstm_model = model
                    best_lstm_scalers = scalers
                    best_seq_length = seq_len

    # Predictions
    y_pred_svr = svr_best.predict(X_test)
    y_pred_pls = pls_best.predict(X_test).flatten()

    y_pred_lstm = np.full(len(y_test), np.nan)
    if best_lstm_model is not None and len(X_test) >= best_seq_length:
        X_test_seq, _ = create_sequences(X_test, y_test, best_seq_length)
        scaler_X, scaler_y = best_lstm_scalers

        X_test_seq_flat = X_test_seq.reshape(-1, X_test_seq.shape[-1])
        X_test_seq_scaled = scaler_X.transform(X_test_seq_flat).reshape(X_test_seq.shape)

        X_test_t = torch.tensor(X_test_seq_scaled, dtype=torch.float32)

        best_lstm_model.eval()
        with torch.no_grad():
            lstm_preds_scaled = best_lstm_model(X_test_t).numpy()
            lstm_preds = scaler_y.inverse_transform(lstm_preds_scaled).flatten()

            # Pad beginning to match original test size
            y_pred_lstm[best_seq_length - 1:] = lstm_preds

    # Metrics calculation
    rmse_svr = mean_squared_error(y_test, y_pred_svr) ** 0.5
    rmse_pls = mean_squared_error(y_test, y_pred_pls) ** 0.5

    valid_lstm_idx = ~np.isnan(y_pred_lstm)
    if np.any(valid_lstm_idx):
        rmse_lstm = mean_squared_error(y_test[valid_lstm_idx], y_pred_lstm[valid_lstm_idx]) ** 0.5
    else:
        rmse_lstm = np.nan

    # Create Output DataFrames
    test_time_col = test_df[lab_time_col].values

    predictions_df = pd.DataFrame({
        'Timestamp': test_time_col,
        'True_Target': y_test,
        'SVR_Pred': y_pred_svr,
        'PLS_Pred': y_pred_pls,
        'LSTM_Pred': y_pred_lstm
    })

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [rmse_svr, rmse_pls, rmse_lstm]
    })

    # Save to Excel
    with pd.ExcelWriter(args.output) as writer:
        predictions_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Results saved to {args.output}")

if __name__ == "__main__":
    main()
