import argparse
import pandas as pd
import numpy as np
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
import torch.optim as optim
import copy
import sys

def detect_time_column(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
        lower_col = str(col).lower()
        if any(keyword in lower_col for keyword in ['time', 'date', 'timestamp', '时间', '日期']):
            try:
                pd.to_datetime(df[col].head(10))
                return col
            except (ValueError, TypeError):
                continue
    # Try parsing the first column
    try:
        pd.to_datetime(df.iloc[:, 0].head(10))
        return df.columns[0]
    except (ValueError, TypeError):
        pass
    raise ValueError("Could not detect time column.")

def align_data(lab_df, rt_df):
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    # Ensure they are datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Drop rows where time is NaT
    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(rt_time_col)

    # Exclude non-numeric columns from rt_df for merging if they're not needed
    rt_cols = [c for c in rt_df.columns if c == rt_time_col or pd.api.types.is_numeric_dtype(rt_df[c])]
    rt_df = rt_df[rt_cols]

    # Identify RT columns to track for dropping NaNs later
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]

    merged_df = pd.merge_asof(
        lab_df, rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Determine the actual names of RT columns in the merged dataframe
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]

    # Drop rows where ALL right-side columns are NaN
    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    # Forward and backward fill remaining NaNs in numeric columns
    merged_df = merged_df.ffill().bfill()

    # Target variable is the first numeric column in lab data excluding time
    target_col = None
    for col in lab_df.columns:
        if col != lab_time_col and pd.api.types.is_numeric_dtype(lab_df[col]):
            target_col = col
            break

    if target_col is None:
        raise ValueError("Could not find a numeric target variable in lab data.")

    return merged_df, target_col, rt_cols_in_merged

def select_features(df, target_col, feature_cols, threshold=0.1):
    correlations = df[feature_cols].apply(lambda x: x.corr(df[target_col]))
    selected_features = correlations[correlations.abs() >= threshold].index.tolist()
    if not selected_features:
        # Fallback to all if none are strongly correlated
        selected_features = feature_cols
    return selected_features

def split_data(df):
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    return train_df, val_df, test_df

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def create_sequences(X, y, seq_length):
    xs, ys = [], []
    for i in range(len(X) - seq_length + 1):
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length - 1])
    return np.array(xs), np.array(ys)

def train_lstm(X_train, y_train, X_val, y_val, seq_length=5, epochs=100, lr=0.01):
    if len(X_train) < seq_length:
        print("Warning: Train dataset too small for LSTM sequences. Using simple model fallback.")
        return None, None

    X_train_seq, y_train_seq = create_sequences(X_train, y_train, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val, y_val, seq_length)

    if len(X_train_seq) == 0 or len(X_val_seq) == 0:
        return None, None

    X_train_t = torch.tensor(X_train_seq, dtype=torch.float32)
    y_train_t = torch.tensor(y_train_seq, dtype=torch.float32).view(-1, 1)
    X_val_t = torch.tensor(X_val_seq, dtype=torch.float32)
    y_val_t = torch.tensor(y_val_seq, dtype=torch.float32).view(-1, 1)

    model = LSTMModel(input_size=X_train.shape[1])
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_loss = float('inf')
    best_model = None
    patience = 10
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        out = model(X_train_t)
        loss = criterion(out.view(-1), y_train_t.view(-1))
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_out = model(X_val_t)
            val_loss = criterion(val_out.view(-1), y_val_t.view(-1)).item()

        if val_loss < best_loss:
            best_loss = val_loss
            best_model = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            break

    if best_model is not None:
        model.load_state_dict(best_model)

    # We also need a scaler for LSTM predictions later
    scaler_X = StandardScaler().fit(X_train)
    scaler_y = StandardScaler().fit(y_train.reshape(-1, 1))

    return model, seq_length

def main():
    parser = argparse.ArgumentParser(description='Soft Sensor Pipeline')
    parser.add_argument('lab_file', help='Path to laboratory data Excel file')
    parser.add_argument('rt_file', help='Path to real-time data Excel file')
    parser.add_argument('-o', '--output', required=True, help='Path to output Excel file')
    args = parser.parse_args()

    lab_df = pd.read_excel(args.lab_file)
    rt_df = pd.read_excel(args.rt_file)

    merged_df, target_col, feature_cols = align_data(lab_df, rt_df)

    selected_features = select_features(merged_df, target_col, feature_cols)
    print(f"Selected features: {selected_features}")

    train_df, val_df, test_df = split_data(merged_df)

    X_train_full = pd.concat([train_df[selected_features], val_df[selected_features]])
    y_train_full = pd.concat([train_df[target_col], val_df[target_col]])

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    # Predefined split for GridSearch
    test_fold = np.concatenate([
        -1 * np.ones(len(train_df)),
        0 * np.ones(len(val_df))
    ])
    if len(val_df) > 0:
        ps = PredefinedSplit(test_fold)
        cv = ps
    else:
        cv = 3 # fallback

    print("Training SVR...")
    svr_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_params = {'svr__C': [0.1, 1, 10], 'svr__gamma': ['scale', 'auto', 0.1, 1]}
    svr_grid = GridSearchCV(svr_pipe, svr_params, cv=cv, scoring='neg_root_mean_squared_error')
    svr_grid.fit(X_train_full.values, y_train_full.values)
    svr_best = svr_grid.best_estimator_
    svr_preds = svr_best.predict(X_test)

    print("Training PLS...")
    max_components = min(len(selected_features), len(X_train_full))
    pls_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    pls_params = {'pls__n_components': list(range(1, max_components + 1))}
    pls_grid = GridSearchCV(pls_pipe, pls_params, cv=cv, scoring='neg_root_mean_squared_error')
    pls_grid.fit(X_train_full.values, y_train_full.values)
    pls_best = pls_grid.best_estimator_
    pls_preds = pls_best.predict(X_test).flatten()

    print("Training LSTM...")
    scaler_X = StandardScaler().fit(X_train)
    scaler_y = StandardScaler().fit(y_train.reshape(-1, 1))

    X_train_sc = scaler_X.transform(X_train)
    y_train_sc = scaler_y.transform(y_train.reshape(-1, 1)).flatten()
    X_val_sc = scaler_X.transform(X_val)
    y_val_sc = scaler_y.transform(y_val.reshape(-1, 1)).flatten()

    lstm_model, seq_length = train_lstm(X_train_sc, y_train_sc, X_val_sc, y_val_sc)

    lstm_preds = np.full(len(X_test), np.nan)
    if lstm_model is not None:
        X_test_sc = scaler_X.transform(X_test)
        if len(X_test_sc) >= seq_length:
            X_test_seq, _ = create_sequences(X_test_sc, np.zeros(len(X_test_sc)), seq_length)
            lstm_model.eval()
            with torch.no_grad():
                preds_sc = lstm_model(torch.tensor(X_test_seq, dtype=torch.float32)).numpy()
                preds = scaler_y.inverse_transform(preds_sc).flatten()
                # Pad predictions to align with test data timestamps
                lstm_preds[seq_length - 1:] = preds

    # Calculate metrics
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    valid_lstm_idx = ~np.isnan(lstm_preds)
    if valid_lstm_idx.sum() > 0:
        lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        lstm_rmse = np.nan

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    time_col = detect_time_column(test_df)
    preds_df = pd.DataFrame({
        'Timestamp': test_df[time_col].values,
        'True_Target': y_test,
        'SVR_Pred': svr_preds,
        'PLS_Pred': pls_preds,
        'LSTM_Pred': lstm_preds
    })

    with pd.ExcelWriter(args.output) as writer:
        preds_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Results saved to {args.output}")
    print(metrics_df)

if __name__ == "__main__":
    main()
