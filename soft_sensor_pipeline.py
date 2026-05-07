import argparse
import pandas as pd
import numpy as np
import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import PredefinedSplit, GridSearchCV
from sklearn.metrics import mean_squared_error
from itertools import product
import warnings

warnings.filterwarnings('ignore')

def detect_time_column(df):
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except Exception:
            continue
    raise ValueError("Could not detect time column.")

def align_data(lab_df, rt_df):
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(by=lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(by=rt_time_col)

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    merged = pd.merge_asof(
        lab_df, rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    rt_origin_cols = []
    for col in rt_df.columns:
        if col == rt_time_col:
            pass
        elif col in lab_df.columns:
            rt_origin_cols.append(f"{col}_rt")
        else:
            rt_origin_cols.append(col)

    if rt_origin_cols:
        merged = merged.dropna(subset=rt_origin_cols, how='all').reset_index(drop=True)
    return merged, lab_time_col

def create_sliding_windows(X, y, seq_length):
    xs, ys = [], []
    for i in range(len(X) - seq_length + 1):
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length - 1])
    return np.array(xs), np.array(ys)

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def train_lstm(X_train, y_train, X_val, y_val, params):
    seq_length = params['seq_length']
    hidden_size = params['hidden_size']
    lr = params['lr']
    epochs = 100
    batch_size = 32

    X_train_seq, y_train_seq = create_sliding_windows(X_train, y_train, seq_length)
    X_val_seq, y_val_seq = create_sliding_windows(X_val, y_val, seq_length)

    if len(X_train_seq) == 0 or len(X_val_seq) == 0:
        return float('inf'), None

    train_dataset = TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32), torch.tensor(y_train_seq, dtype=torch.float32))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)

    model = LSTMModel(X_train.shape[1], hidden_size)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float('inf')
    best_model = None
    patience = 10
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs.view(-1), batch_y.view(-1))
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_outputs = model(torch.tensor(X_val_seq, dtype=torch.float32))
            val_loss = criterion(val_outputs.view(-1), torch.tensor(y_val_seq, dtype=torch.float32).view(-1)).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    if best_model is not None:
        model.load_state_dict(best_model)
    return best_val_loss, model

def main():
    parser = argparse.ArgumentParser(description="Soft Sensor Pipeline")
    parser.add_argument('lab_data', help="Laboratory data file (.xlsx)")
    parser.add_argument('rt_data', help="Real-time data file (.xlsx)")
    parser.add_argument('-o', '--output', required=True, help="Output file (.xlsx)")
    args = parser.parse_args()

    lab_df = pd.read_excel(args.lab_data)
    rt_df = pd.read_excel(args.rt_data)

    merged, time_col = align_data(lab_df, rt_df)

    lab_numeric_cols = lab_df.select_dtypes(include=[np.number]).columns.tolist()
    if time_col in lab_numeric_cols:
        lab_numeric_cols.remove(time_col)

    if not lab_numeric_cols:
        raise ValueError("No numeric target column found in laboratory data.")

    target_col = lab_numeric_cols[0]

    merged = merged.dropna(subset=[target_col]).reset_index(drop=True)
    merged = merged.ffill().bfill()

    n_total = len(merged)
    if n_total < 5:
        raise ValueError("Not enough data points after merge and cleanup.")

    train_end = int(n_total * 0.7)
    val_end = int(n_total * 0.85)

    # Need at least seq_length samples in val/test. We enforce reasonable size or adjust
    train_df = merged.iloc[:train_end]
    val_df = merged.iloc[train_end:val_end]
    test_df = merged.iloc[val_end:]

    numeric_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
    if target_col in numeric_cols:
        numeric_cols.remove(target_col)

    selected_features = []
    for col in numeric_cols:
        # Standard deviation > 0 to compute correlation
        if train_df[col].std() > 0:
            corr = train_df[col].corr(train_df[target_col])
            if pd.notna(corr) and abs(corr) > 0.1:
                selected_features.append(col)

    if not selected_features:
        selected_features = numeric_cols

    if not selected_features:
        raise ValueError("No features available for modeling.")

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    X_cv = np.vstack((X_train, X_val))
    y_cv = np.concatenate((y_train, y_val))
    test_fold = np.concatenate((np.full(len(X_train), -1), np.zeros(len(X_val))))
    ps = PredefinedSplit(test_fold)

    print(f"Features selected: {selected_features}")

    svr_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_params = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto'],
        'svr__epsilon': [0.01, 0.1, 0.2]
    }
    svr_grid = GridSearchCV(svr_pipe, svr_params, cv=ps, scoring='neg_mean_squared_error')
    svr_grid.fit(X_cv, y_cv)
    best_svr = svr_grid.best_estimator_
    svr_preds = best_svr.predict(X_test)
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5
    print(f"SVR RMSE: {svr_rmse:.4f}")

    max_components = min(len(selected_features), len(X_cv))
    if max_components < 1:
        max_components = 1

    pls_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    pls_params = {
        'pls__n_components': range(1, max_components + 1)
    }
    pls_grid = GridSearchCV(pls_pipe, pls_params, cv=ps, scoring='neg_mean_squared_error')
    pls_grid.fit(X_cv, y_cv)
    best_pls = pls_grid.best_estimator_
    pls_preds = best_pls.predict(X_test).flatten()
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5
    print(f"PLS RMSE: {pls_rmse:.4f}")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    lstm_grid_params = {
        'seq_length': [2, 3, 5],
        'hidden_size': [16, 32],
        'lr': [0.01, 0.001]
    }

    best_lstm_loss = float('inf')
    best_lstm_model = None
    best_seq_length = None

    for seq_len, hidden_sz, lr in product(lstm_grid_params['seq_length'], lstm_grid_params['hidden_size'], lstm_grid_params['lr']):
        if len(X_train_scaled) <= seq_len or len(X_val_scaled) <= seq_len:
            continue

        params = {'seq_length': seq_len, 'hidden_size': hidden_sz, 'lr': lr}
        val_loss, model = train_lstm(X_train_scaled, y_train, X_val_scaled, y_val, params)
        if val_loss < best_lstm_loss and model is not None:
            best_lstm_loss = val_loss
            best_lstm_model = model
            best_seq_length = seq_len

    if best_lstm_model is not None and len(X_test_scaled) >= best_seq_length:
        X_test_seq, y_test_seq = create_sliding_windows(X_test_scaled, y_test, best_seq_length)
        if len(X_test_seq) > 0:
            best_lstm_model.eval()
            with torch.no_grad():
                lstm_test_preds = best_lstm_model(torch.tensor(X_test_seq, dtype=torch.float32)).view(-1).numpy()

            lstm_preds = np.full(len(X_test), np.nan)
            lstm_preds[best_seq_length - 1:] = lstm_test_preds

            valid_lstm_idx = ~np.isnan(lstm_preds)
            if np.sum(valid_lstm_idx) > 0:
                lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
            else:
                lstm_rmse = np.nan
        else:
            lstm_preds = np.full(len(X_test), np.nan)
            lstm_rmse = np.nan
    else:
        lstm_preds = np.full(len(X_test), np.nan)
        lstm_rmse = np.nan

    if not np.isnan(lstm_rmse):
        print(f"LSTM RMSE: {lstm_rmse:.4f}")
    else:
        print("LSTM RMSE: NaN (not enough data)")

    results_df = test_df.copy()
    results_df['SVR_Prediction'] = svr_preds
    results_df['PLS_Prediction'] = pls_preds
    results_df['LSTM_Prediction'] = lstm_preds

    results_df.to_excel(args.output, index=False)
    print(f"Predictions saved to {args.output}")

if __name__ == '__main__':
    main()
