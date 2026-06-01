import argparse
import pandas as pd
import numpy as np
import copy
import warnings
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings('ignore')

def detect_time_column(df):
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in common_names:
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
    raise ValueError("Could not detect time column")

def align_data(lab_df, rt_df):
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    lab_df = lab_df.sort_values(lab_time_col)
    rt_df = rt_df.sort_values(rt_time_col)

    # Merge asof
    rt_cols_to_check = rt_df.columns.tolist()
    merged = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='backward', suffixes=('', '_rt'))

    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]
    rt_cols_in_merged = [c for c in rt_cols_in_merged if c in merged.columns and c != rt_time_col]

    merged = merged.dropna(subset=rt_cols_in_merged, how='all')

    return merged, lab_time_col

def create_sliding_windows(X, y, seq_length):
    xs = []
    ys = []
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

def train_pytorch_lstm(X_train, y_train, X_val, y_val, seq_length=3, max_epochs=100):
    # Hyperparameter search grid
    hidden_sizes = [16, 32]
    lrs = [0.01, 0.001]

    best_loss = float('inf')
    best_model_state = None
    best_params = None

    X_train_seq, y_train_seq = create_sliding_windows(X_train, y_train, seq_length)
    if len(X_val) >= seq_length:
        X_val_seq, y_val_seq = create_sliding_windows(X_val, y_val, seq_length)
    else:
        # Fallback if val set is too small
        X_val_seq, y_val_seq = X_train_seq, y_train_seq

    train_dataset = TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32), torch.tensor(y_train_seq, dtype=torch.float32))
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

    val_X_t = torch.tensor(X_val_seq, dtype=torch.float32)
    val_y_t = torch.tensor(y_val_seq, dtype=torch.float32)

    for hidden_size in hidden_sizes:
        for lr in lrs:
            model = LSTMModel(input_size=X_train.shape[1], hidden_size=hidden_size)
            criterion = nn.MSELoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)

            patience = 10
            patience_counter = 0
            curr_best_loss = float('inf')
            curr_best_model_state = None

            for epoch in range(max_epochs):
                model.train()
                for batch_X, batch_y in train_loader:
                    optimizer.zero_grad()
                    outputs = model(batch_X)
                    loss = criterion(outputs.view(-1), batch_y.view(-1))
                    loss.backward()
                    optimizer.step()

                model.eval()
                with torch.no_grad():
                    val_outputs = model(val_X_t)
                    val_loss = criterion(val_outputs.view(-1), val_y_t.view(-1)).item()

                if val_loss < curr_best_loss:
                    curr_best_loss = val_loss
                    curr_best_model_state = copy.deepcopy(model.state_dict())
                    patience_counter = 0
                else:
                    patience_counter += 1

                if patience_counter >= patience:
                    break

            if curr_best_loss < best_loss:
                best_loss = curr_best_loss
                best_model_state = curr_best_model_state
                best_params = {'hidden_size': hidden_size, 'lr': lr}

    best_model = LSTMModel(input_size=X_train.shape[1], hidden_size=best_params['hidden_size'])
    best_model.load_state_dict(best_model_state)
    return best_model

def main():
    parser = argparse.ArgumentParser(description='Soft Sensor Pipeline')
    parser.add_argument('lab_data_file', help='Path to lab data xlsx file')
    parser.add_argument('rt_data_file', help='Path to rt data xlsx file')
    parser.add_argument('-o', '--output', required=True, help='Output xlsx file')
    args = parser.parse_args()

    lab_df = pd.read_excel(args.lab_data_file)
    rt_df = pd.read_excel(args.rt_data_file)

    merged, time_col = align_data(lab_df, rt_df)

    # Ensure missing values are filled
    merged = merged.ffill().bfill()

    # Assume lab_df had a single non-time column as target initially
    lab_cols = [c for c in pd.read_excel(args.lab_data_file).columns if c != detect_time_column(pd.read_excel(args.lab_data_file))]
    target_col = lab_cols[0]

    n_samples = len(merged)
    train_end = int(n_samples * 0.7)
    val_end = int(n_samples * 0.85)

    train_df = merged.iloc[:train_end]
    val_df = merged.iloc[train_end:val_end]
    test_df = merged.iloc[val_end:]

    # Feature selection based on Pearson correlation on training set
    numeric_cols = train_df.select_dtypes(include=[np.number]).columns
    feature_cols = [c for c in numeric_cols if c != target_col and c != time_col]

    selected_features = []
    for col in feature_cols:
        corr = train_df[col].corr(train_df[target_col])
        if pd.notna(corr) and abs(corr) > 0.1:
            selected_features.append(col)

    if not selected_features:
        # Fallback if none selected
        selected_features = feature_cols

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    # Predefined validation split for GridSearchCV
    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))

    test_fold = np.zeros(X_train_val.shape[0])
    test_fold[:len(X_train)] = -1
    ps = PredefinedSplit(test_fold)

    cv_strategy = ps if len(X_val) > 0 else 3

    # Train SVR
    svr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_param_grid = {
        'svr__C': [0.1, 1.0, 10.0],
        'svr__epsilon': [0.01, 0.1, 0.2]
    }
    svr_search = GridSearchCV(svr_pipeline, svr_param_grid, cv=cv_strategy, scoring='neg_mean_squared_error')
    svr_search.fit(X_train_val, y_train_val)
    svr_best = svr_search.best_estimator_
    svr_preds = svr_best.predict(X_test)

    # Train PLS
    max_components = min(len(selected_features), len(X_train_val))
    if max_components == 0:
        max_components = 1
    pls_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    pls_param_grid = {
        'pls__n_components': range(1, max_components + 1)
    }
    pls_search = GridSearchCV(pls_pipeline, pls_param_grid, cv=cv_strategy, scoring='neg_mean_squared_error')
    pls_search.fit(X_train_val, y_train_val)
    pls_best = pls_search.best_estimator_
    pls_preds = pls_best.predict(X_test).flatten()

    # Train LSTM
    seq_length = 3
    # Standardize LSTM data
    lstm_scaler = StandardScaler()
    X_train_val_scaled = lstm_scaler.fit_transform(X_train_val)
    X_test_scaled = lstm_scaler.transform(X_test)

    X_train_scaled = X_train_val_scaled[:len(X_train)]
    X_val_scaled = X_train_val_scaled[len(X_train):]

    lstm_model = train_pytorch_lstm(X_train_scaled, y_train, X_val_scaled, y_val, seq_length=seq_length)
    lstm_model.eval()

    if len(X_test_scaled) >= seq_length:
        X_test_seq, _ = create_sliding_windows(X_test_scaled, y_test, seq_length)
        with torch.no_grad():
            lstm_preds_seq = lstm_model(torch.tensor(X_test_seq, dtype=torch.float32)).view(-1).numpy()
        lstm_preds = np.full(len(X_test_scaled), np.nan)
        lstm_preds[seq_length - 1:] = lstm_preds_seq
    else:
        lstm_preds = np.full(len(X_test_scaled), np.nan)

    # Calculate Metrics
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    valid_lstm_idx = ~np.isnan(lstm_preds)
    if np.any(valid_lstm_idx):
        lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        lstm_rmse = np.nan

    # Create Output DataFrames
    preds_df = pd.DataFrame({
        'Timestamp': test_df[time_col].values,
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
        preds_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Pipeline complete. Results saved to {args.output}")

if __name__ == '__main__':
    main()
