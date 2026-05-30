import argparse
import pandas as pd
import numpy as np
import openpyxl
import copy
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import PredefinedSplit, GridSearchCV
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

def find_time_column(df):
    common_headers = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in common_headers:
            return col
    # fallback to parsing first 10 rows
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except:
            pass
    raise ValueError("Could not auto-detect time column.")

def create_lstm_dataset(X, y, seq_length):
    X_seq, y_seq = [], []
    for i in range(len(X) - seq_length + 1):
        X_seq.append(X[i : i + seq_length])
        y_seq.append(y[i + seq_length - 1])
    return np.array(X_seq), np.array(y_seq)

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def main():
    parser = argparse.ArgumentParser(description="Soft Sensor Pipeline")
    parser.add_argument('lab_data', help="Laboratory data file (.xlsx)")
    parser.add_argument('rt_data', help="Real-time data file (.xlsx)")
    parser.add_argument('-o', '--output', required=True, help="Output file (.xlsx)")
    args = parser.parse_args()

    # Load data
    lab_df = pd.read_excel(args.lab_data)
    rt_df = pd.read_excel(args.rt_data)

    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df.dropna(subset=[lab_time_col], inplace=True)
    rt_df.dropna(subset=[rt_time_col], inplace=True)

    lab_df.sort_values(lab_time_col, inplace=True)
    rt_df.sort_values(rt_time_col, inplace=True)

    # Merge asof
    rt_cols_to_check = rt_df.columns.tolist()
    merged_df = pd.merge_asof(
        lab_df, rt_df,
        left_on=lab_time_col, right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]
    rt_cols_in_merged = [c for c in rt_cols_in_merged if c in merged_df.columns and c != rt_time_col]
    merged_df.dropna(subset=rt_cols_in_merged, how='all', inplace=True)

    # Assume target is the first numeric column from lab_df not being time
    target_col = None
    for col in lab_df.columns:
        if col != lab_time_col and pd.api.types.is_numeric_dtype(merged_df[col]):
            target_col = col
            break
    if target_col is None:
        raise ValueError("Could not find a numeric target variable in lab data.")

    # Sort again just in case
    merged_df.sort_values(lab_time_col, inplace=True)
    merged_df.reset_index(drop=True, inplace=True)
    merged_df = merged_df.ffill().bfill() # apply direct fillna equivalents and reassign

    # Identify numeric feature columns
    feature_cols = [c for c in merged_df.columns if pd.api.types.is_numeric_dtype(merged_df[c]) and c != target_col and c != lab_time_col and c != rt_time_col]

    # Data Splitting
    n_total = len(merged_df)
    n_train = int(n_total * 0.7)
    n_val = int(n_total * 0.15)
    n_test = n_total - n_train - n_val

    train_df = merged_df.iloc[:n_train]
    val_df = merged_df.iloc[n_train:n_train+n_val]
    test_df = merged_df.iloc[n_train+n_val:]

    # Feature selection on training set
    correlations = train_df[feature_cols + [target_col]].corr()[target_col]
    selected_features = correlations[feature_cols][correlations[feature_cols].abs() > 0.1].index.tolist()
    if not selected_features:
        selected_features = feature_cols # fallback

    # Prepare X, y
    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    # Predefined Split for sklearn models
    X_train_val = np.concatenate([X_train, X_val], axis=0)
    y_train_val = np.concatenate([y_train, y_val], axis=0)
    test_fold = np.concatenate([-1 * np.ones(len(X_train)), np.zeros(len(X_val))])

    if len(X_val) > 0 and len(X_train) > 0:
        cv = PredefinedSplit(test_fold)
    else:
        cv = 3 # fallback

    # --- SVR ---
    svr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_param_grid = {
        'svr__C': [0.1, 1.0, 10.0],
        'svr__gamma': ['scale', 'auto']
    }
    svr_search = GridSearchCV(svr_pipeline, svr_param_grid, cv=cv, scoring='neg_mean_squared_error')
    svr_search.fit(X_train_val, y_train_val)
    best_svr = svr_search.best_estimator_
    svr_preds = best_svr.predict(X_test)

    # --- PLS ---
    max_components = min(len(selected_features), len(X_train_val))
    pls_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    pls_param_grid = {
        'pls__n_components': range(1, max_components + 1)
    }
    pls_search = GridSearchCV(pls_pipeline, pls_param_grid, cv=cv, scoring='neg_mean_squared_error')
    pls_search.fit(X_train_val, y_train_val)
    best_pls = pls_search.best_estimator_
    pls_preds = best_pls.predict(X_test).flatten()

    # --- PyTorch LSTM ---
    seq_length = 3
    if len(X_train) > seq_length:
        scaler_X = StandardScaler().fit(X_train)
        scaler_y = StandardScaler().fit(y_train.reshape(-1, 1))

        X_train_scaled = scaler_X.transform(X_train)
        y_train_scaled = scaler_y.transform(y_train.reshape(-1, 1)).flatten()
        X_val_scaled = scaler_X.transform(X_val)
        y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1)).flatten()
        X_test_scaled = scaler_X.transform(X_test)

        # We need full context for test, so concatenate last val data with test data
        X_test_full_scaled = scaler_X.transform(np.concatenate([X_val[-(seq_length-1):] if seq_length > 1 and len(X_val) >= seq_length-1 else X_train[-(seq_length-1):], X_test], axis=0)) if seq_length > 1 else scaler_X.transform(X_test)

        X_train_seq, y_train_seq = create_lstm_dataset(X_train_scaled, y_train_scaled, seq_length)
        X_val_seq, y_val_seq = create_lstm_dataset(X_val_scaled, y_val_scaled, seq_length)
        X_test_seq, _ = create_lstm_dataset(X_test_full_scaled, np.zeros(len(X_test_full_scaled)), seq_length)

        train_loader = DataLoader(TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32), torch.tensor(y_train_seq, dtype=torch.float32)), batch_size=16, shuffle=True)
        val_loader = DataLoader(TensorDataset(torch.tensor(X_val_seq, dtype=torch.float32), torch.tensor(y_val_seq, dtype=torch.float32)), batch_size=16, shuffle=False)

        # Simple grid search for LSTM
        best_lstm_model = None
        best_val_loss = float('inf')

        # Just simple fixed hyperparams for robustness or loop
        hidden_sizes = [32, 64]
        lrs = [0.01, 0.001]

        criterion = nn.MSELoss()

        for hs in hidden_sizes:
            for lr in lrs:
                model = LSTMModel(input_size=len(selected_features), hidden_size=hs)
                optimizer = optim.Adam(model.parameters(), lr=lr)

                # train
                epochs = 20
                for epoch in range(epochs):
                    model.train()
                    for batch_X, batch_y in train_loader:
                        optimizer.zero_grad()
                        outputs = model(batch_X)
                        loss = criterion(outputs.view(-1), batch_y.view(-1))
                        loss.backward()
                        optimizer.step()

                # validate
                model.eval()
                val_loss = 0.0
                with torch.no_grad():
                    for batch_X, batch_y in val_loader:
                        outputs = model(batch_X)
                        loss = criterion(outputs.view(-1), batch_y.view(-1))
                        val_loss += loss.item()

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_lstm_model = copy.deepcopy(model)

        best_lstm_model.eval()
        with torch.no_grad():
            lstm_preds_scaled = best_lstm_model(torch.tensor(X_test_seq, dtype=torch.float32)).numpy().flatten()
        lstm_preds = scaler_y.inverse_transform(lstm_preds_scaled.reshape(-1, 1)).flatten()

        # If test length is smaller than expected, pad
        if len(lstm_preds) < len(y_test):
            pad = np.full(len(y_test) - len(lstm_preds), np.nan)
            lstm_preds = np.concatenate([pad, lstm_preds])
        elif len(lstm_preds) > len(y_test):
            lstm_preds = lstm_preds[-len(y_test):]

    else:
        lstm_preds = np.full(len(y_test), np.nan)

    # Evaluate metrics
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    valid_lstm_idx = ~np.isnan(lstm_preds)
    if valid_lstm_idx.sum() > 0:
        lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        lstm_rmse = np.nan

    # Outputs
    test_timestamps = test_df[lab_time_col].values

    preds_df = pd.DataFrame({
        'Timestamp': test_timestamps,
        'True_Target': y_test,
        'SVR_Pred': svr_preds,
        'PLS_Pred': pls_preds,
        'LSTM_Pred': lstm_preds
    })

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output, engine='openpyxl') as writer:
        preds_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Pipeline finished. Output written to {args.output}")

if __name__ == '__main__':
    main()
