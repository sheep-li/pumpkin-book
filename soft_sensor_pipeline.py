import pandas as pd
import numpy as np
import argparse
import copy
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

def find_time_column(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    keywords = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if any(kw in str(col).lower() for kw in keywords):
            try:
                pd.to_datetime(df[col].head(10))
                return col
            except Exception:
                pass

    for col in df.columns:
        if df[col].dtype == object or df[col].dtype == str:
            try:
                pd.to_datetime(df[col].head(10))
                return col
            except Exception:
                pass
    raise ValueError("Cannot find a suitable time column.")

def align_data(lab_file, rt_file):
    lab_df = pd.read_excel(lab_file)
    rt_df = pd.read_excel(rt_file)

    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(rt_time_col)

    # Fill NA in rt_df before merge
    rt_df = rt_df.ffill().bfill()

    merged_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='backward', suffixes=('', '_rt'))

    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]

    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    return merged_df, lab_time_col, rt_cols_in_merged

def select_features(df, target_col, feature_cols, k=10):
    corrs = []
    for col in feature_cols:
        corr = df[col].corr(df[target_col])
        if not np.isnan(corr):
            corrs.append((col, abs(corr)))
    corrs.sort(key=lambda x: x[1], reverse=True)
    selected_features = [x[0] for x in corrs[:k]]
    return selected_features

def create_sequences(data, target, seq_length):
    xs = []
    ys = []
    for i in range(len(data) - seq_length + 1):
        x = data[i:(i + seq_length)]
        y = target[i + seq_length - 1]
        xs.append(x)
        ys.append(y)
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

def train_lstm(X_train, y_train, X_val, y_val, seq_length=5, epochs=100, lr=0.01):
    X_train_seq, y_train_seq = create_sequences(X_train, y_train, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val, y_val, seq_length)

    X_train_t = torch.tensor(X_train_seq, dtype=torch.float32)
    y_train_t = torch.tensor(y_train_seq, dtype=torch.float32)
    X_val_t = torch.tensor(X_val_seq, dtype=torch.float32)
    y_val_t = torch.tensor(y_val_seq, dtype=torch.float32)

    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)

    model = LSTMModel(input_size=X_train.shape[1], hidden_size=64)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_loss = float('inf')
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
            val_outputs = model(X_val_t)
            val_loss = criterion(val_outputs.view(-1), y_val_t.view(-1)).item()

        if val_loss < best_loss:
            best_loss = val_loss
            best_model = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    model.load_state_dict(best_model)
    return model, seq_length

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("lab_file")
    parser.add_argument("rt_file")
    parser.add_argument("-o", "--output", default="output.xlsx")
    args = parser.parse_args()

    df, time_col, rt_cols = align_data(args.lab_file, args.rt_file)

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    lab_numeric_cols = [c for c in numeric_cols if c not in rt_cols]
    if not lab_numeric_cols:
        raise ValueError("No numeric target column found in lab data.")
    target_col = lab_numeric_cols[0]

    df = df.dropna(subset=[target_col]).reset_index(drop=True)

    selected_features = select_features(df, target_col, rt_cols, k=min(10, len(rt_cols)))

    X = df[selected_features].values
    y = df[target_col].values
    timestamps = df[time_col].values

    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]
    test_timestamps = timestamps[val_end:]

    X_train_val = np.concatenate((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))
    test_fold = np.concatenate(([-1] * len(X_train), [0] * len(X_val)))

    # SVR
    svr_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto', 0.1, 1]
    }

    if len(np.unique(test_fold)) > 1:
        ps = PredefinedSplit(test_fold)
        svr_grid = GridSearchCV(svr_pipe, svr_param_grid, cv=ps, scoring='neg_mean_squared_error')
    else:
        svr_grid = GridSearchCV(svr_pipe, svr_param_grid, cv=3, scoring='neg_mean_squared_error')

    svr_grid.fit(X_train_val, y_train_val)
    svr_preds = svr_grid.predict(X_test)
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5

    # PLS
    pls_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    max_comp = min(X_train_val.shape[1], X_train_val.shape[0])
    pls_param_grid = {
        'pls__n_components': range(1, min(10, max_comp + 1))
    }

    if len(np.unique(test_fold)) > 1:
        ps = PredefinedSplit(test_fold)
        pls_grid = GridSearchCV(pls_pipe, pls_param_grid, cv=ps, scoring='neg_mean_squared_error')
    else:
        pls_grid = GridSearchCV(pls_pipe, pls_param_grid, cv=3, scoring='neg_mean_squared_error')

    pls_grid.fit(X_train_val, y_train_val)
    pls_preds = pls_grid.predict(X_test).flatten()
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    # LSTM
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    seq_length = 5
    lstm_model, _ = train_lstm(X_train_scaled, y_train, X_val_scaled, y_val, seq_length=seq_length)

    # Create test sequences (need padding if we just test on X_test)
    if len(X_test) >= seq_length:
        X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test, seq_length)
        lstm_model.eval()
        with torch.no_grad():
            lstm_preds_seq = lstm_model(torch.tensor(X_test_seq, dtype=torch.float32)).view(-1).numpy()

        lstm_preds = np.full(len(y_test), np.nan)
        lstm_preds[seq_length-1:] = lstm_preds_seq

        valid_lstm_idx = ~np.isnan(lstm_preds)
        lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        lstm_preds = np.full(len(y_test), np.nan)
        lstm_rmse = np.nan

    # Results
    pred_df = pd.DataFrame({
        'Timestamp': test_timestamps,
        'True_Value': y_test,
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

    print(f"Done. Saved to {args.output}")

if __name__ == "__main__":
    main()
