import argparse
import copy
import numpy as np
import pandas as pd
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
import torch.optim as optim

def find_time_column(df):
    common_headers = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in common_headers:
            return col

    # Try parsing first 10 rows
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except Exception:
            pass
    return None

def align_data(lab_df, rt_df):
    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    if not lab_time_col or not rt_time_col:
        raise ValueError("Could not find time columns in data")

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(by=lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(by=rt_time_col)

    rt_cols = [c for c in rt_df.columns if c != rt_time_col]

    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    rt_cols_to_check = [c + '_rt' if c in lab_df.columns else c for c in rt_cols]
    if len(rt_cols_to_check) > 0:
        merged_df = merged_df.dropna(subset=rt_cols_to_check, how='all')

    return merged_df, lab_time_col

def create_sequences(X, y, seq_length):
    xs, ys = [], []
    for i in range(len(X) - seq_length + 1):
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length - 1])
    return np.array(xs), np.array(ys)

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def train_lstm(X_train, y_train, X_val, y_val, X_test, y_test, seq_lengths=[3, 5], hidden_sizes=[16, 32], lr=0.01, epochs=100):
    best_val_rmse = float('inf')
    best_model = None
    best_seq_len = 3

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    if len(X_val) > 0:
        X_val_scaled = scaler.transform(X_val)
    else:
        X_val_scaled = np.array([])
    X_test_scaled = scaler.transform(X_test)

    for seq_len in seq_lengths:
        if len(X_train_scaled) < seq_len:
            continue

        X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train.values, seq_len)
        if len(X_val_scaled) >= seq_len:
            X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val.values, seq_len)
        else:
            X_val_seq, y_val_seq = np.array([]), np.array([])

        X_train_t = torch.tensor(X_train_seq, dtype=torch.float32)
        y_train_t = torch.tensor(y_train_seq, dtype=torch.float32)

        if len(X_val_seq) > 0:
            X_val_t = torch.tensor(X_val_seq, dtype=torch.float32)
            y_val_t = torch.tensor(y_val_seq, dtype=torch.float32)

        for hidden_size in hidden_sizes:
            model = LSTMModel(input_size=X_train.shape[1], hidden_size=hidden_size)
            criterion = nn.MSELoss()
            optimizer = optim.Adam(model.parameters(), lr=lr)

            for epoch in range(epochs):
                model.train()
                optimizer.zero_grad()
                outputs = model(X_train_t)
                loss = criterion(outputs.view(-1), y_train_t.view(-1))
                loss.backward()
                optimizer.step()

            if len(X_val_seq) > 0:
                model.eval()
                with torch.no_grad():
                    val_outputs = model(X_val_t)
                    val_rmse = mean_squared_error(y_val_t.numpy(), val_outputs.numpy()) ** 0.5
            else:
                val_rmse = loss.item() ** 0.5

            if val_rmse < best_val_rmse:
                best_val_rmse = val_rmse
                best_model = copy.deepcopy(model)
                best_seq_len = seq_len

    # Evaluate on test set
    if len(X_test_scaled) >= best_seq_len:
        X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test.values, best_seq_len)
        X_test_t = torch.tensor(X_test_seq, dtype=torch.float32)
        best_model.eval()
        with torch.no_grad():
            test_preds = best_model(X_test_t).numpy().flatten()

        preds_padded = np.full(len(X_test_scaled), np.nan)
        preds_padded[best_seq_len - 1:] = test_preds
        return preds_padded, best_seq_len
    else:
        return np.full(len(X_test_scaled), np.nan), best_seq_len


def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Pipeline")
    parser.add_argument("lab_data", help="Path to laboratory data xlsx")
    parser.add_argument("rt_data", help="Path to real-time data xlsx")
    parser.add_argument("-o", "--output", default="output.xlsx", help="Output xlsx file path")
    args = parser.parse_args()

    # 1. Align Data
    lab_df = pd.read_excel(args.lab_data)
    rt_df = pd.read_excel(args.rt_data)

    merged_df, time_col = align_data(lab_df, rt_df)

    # Assume target is the first numeric column from lab_df not named as time_col
    target_col = None
    for col in lab_df.columns:
        if col != time_col and pd.api.types.is_numeric_dtype(lab_df[col]):
            target_col = col
            break

    if not target_col:
        raise ValueError("Could not find a numeric target column in laboratory data")

    merged_df = merged_df.dropna(subset=[target_col])

    # Sort just to be sure
    merged_df = merged_df.sort_values(by=time_col).reset_index(drop=True)

    # 2. Data Splitting (70% train, 15% validation, 15% test)
    n = len(merged_df)
    train_end = int(0.7 * n)
    val_end = int(0.85 * n)

    train_df = merged_df.iloc[:train_end]
    val_df = merged_df.iloc[train_end:val_end]
    test_df = merged_df.iloc[val_end:]

    # 3. Feature Selection (on training set)
    # Strictly numeric
    numeric_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
    if target_col in numeric_cols:
        numeric_cols.remove(target_col)

    selected_features = []
    for col in numeric_cols:
        corr = train_df[col].corr(train_df[target_col])
        if pd.notnull(corr) and abs(corr) > 0.1:
            selected_features.append(col)

    if not selected_features:
        print("Warning: No features selected. Using all numeric features.")
        selected_features = numeric_cols

    X_train = train_df[selected_features]
    y_train = train_df[target_col]
    X_val = val_df[selected_features]
    y_val = val_df[target_col]
    X_test = test_df[selected_features]
    y_test = test_df[target_col]

    # For sklearn grid search with predefined validation split
    X_train_val = pd.concat([X_train, X_val], axis=0)
    y_train_val = pd.concat([y_train, y_val], axis=0)

    test_fold = np.concatenate([
        np.full(len(X_train), -1),
        np.full(len(X_val), 0)
    ])
    ps = PredefinedSplit(test_fold)

    cv_strategy = ps if len(X_val) > 0 else 3

    results = pd.DataFrame({
        time_col: test_df[time_col],
        'Actual': y_test.values
    })

    # Forward/backward fill missing values for models
    X_train_val = X_train_val.ffill().bfill().fillna(0)
    X_train = X_train.ffill().bfill().fillna(0)
    X_val = X_val.ffill().bfill().fillna(0)
    X_test = X_test.ffill().bfill().fillna(0)

    metrics = []

    # SVR
    svr_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_params = {'svr__C': [0.1, 1.0, 10.0], 'svr__gamma': ['scale', 'auto']}
    svr_grid = GridSearchCV(svr_pipe, svr_params, cv=cv_strategy, scoring='neg_mean_squared_error')
    svr_grid.fit(X_train_val, y_train_val)
    svr_preds = svr_grid.predict(X_test)
    results['SVR_Pred'] = svr_preds
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5
    metrics.append({'Model': 'SVR', 'RMSE': svr_rmse})

    # PLS
    pls_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    max_components = min(X_train_val.shape[1], X_train_val.shape[0])
    # limit n_components to avoid fit failures
    n_components_range = list(range(1, min(10, max_components + 1)))
    pls_params = {'pls__n_components': n_components_range}
    pls_grid = GridSearchCV(pls_pipe, pls_params, cv=cv_strategy, scoring='neg_mean_squared_error')
    pls_grid.fit(X_train_val, y_train_val)
    pls_preds = pls_grid.predict(X_test).flatten()
    results['PLS_Pred'] = pls_preds
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5
    metrics.append({'Model': 'PLS', 'RMSE': pls_rmse})

    # LSTM
    lstm_preds, seq_len = train_lstm(X_train, y_train, X_val, y_val, X_test, y_test)
    results['LSTM_Pred'] = lstm_preds

    valid_lstm_idx = ~np.isnan(lstm_preds)
    if valid_lstm_idx.sum() > 0:
        lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        lstm_rmse = np.nan
    metrics.append({'Model': 'LSTM', 'RMSE': lstm_rmse})

    metrics_df = pd.DataFrame(metrics)

    with pd.ExcelWriter(args.output) as writer:
        results.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Pipeline completed successfully. Results saved to {args.output}")

if __name__ == "__main__":
    main()
