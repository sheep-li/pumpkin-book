import argparse
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, PredefinedSplit, KFold
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import copy
import warnings

warnings.filterwarnings('ignore')

def detect_time_col(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    for col in df.columns:
        col_lower = str(col).lower()
        if any(kw in col_lower for kw in ['time', 'date', 'timestamp', '时间', '日期']):
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except:
                pass

    for col in df.columns:
        if df[col].dtype != 'object':
            continue
        try:
            pd.to_datetime(df[col].head(10))
            df[col] = pd.to_datetime(df[col])
            return col
        except:
            pass

    raise ValueError("Time column could not be detected.")

def get_target_col(df, time_col):
    for col in df.columns:
        if col != time_col and pd.api.types.is_numeric_dtype(df[col]):
            return col
    raise ValueError("Target column could not be detected.")

def align_data(lab_df, rt_df):
    lab_time_col = detect_time_col(lab_df)
    rt_time_col = detect_time_col(rt_df)

    # Drop rows with NaT in time columns and sort
    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(rt_time_col)

    rt_cols_to_check = rt_df.columns.tolist()

    # Merge asof backward
    merged = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='backward', suffixes=('', '_rt'))

    # Resolve post-merge column names to correctly drop missing values if necessary
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check if c != rt_time_col]

    merged = merged.dropna(subset=rt_cols_in_merged, how='all')
    merged = merged.ffill().bfill()

    return merged, lab_time_col

def perform_feature_selection(df, target_col, time_col, threshold=0.1):
    features = [c for c in df.columns if c not in [time_col, target_col] and pd.api.types.is_numeric_dtype(df[c])]
    selected_features = []

    for f in features:
        corr = df[f].corr(df[target_col])
        if pd.notna(corr) and abs(corr) >= threshold:
            selected_features.append(f)

    if not selected_features:
        selected_features = features # Fallback to all numeric if none pass threshold

    return selected_features

def create_lstm_sequences(X, y, seq_length):
    xs, ys = [], []
    for i in range(len(X) - seq_length + 1):
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length - 1])
    return np.array(xs), np.array(ys)

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def train_lstm(X_train, y_train, X_valid, y_valid, seq_length=5):
    X_train_seq, y_train_seq = create_lstm_sequences(X_train, y_train, seq_length)
    X_valid_seq, y_valid_seq = create_lstm_sequences(X_valid, y_valid, seq_length)

    if len(X_train_seq) == 0 or len(X_valid_seq) == 0:
        return None, seq_length

    train_dataset = TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32), torch.tensor(y_train_seq, dtype=torch.float32))
    valid_dataset = TensorDataset(torch.tensor(X_valid_seq, dtype=torch.float32), torch.tensor(y_valid_seq, dtype=torch.float32))

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=32, shuffle=False)

    model = LSTMModel(input_size=X_train.shape[1])
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    best_loss = float('inf')
    best_model_wts = copy.deepcopy(model.state_dict())
    patience = 10
    epochs_no_improve = 0

    for epoch in range(100):
        model.train()
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs.view(-1), batch_y.view(-1))
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y in valid_loader:
                outputs = model(batch_x)
                loss = criterion(outputs.view(-1), batch_y.view(-1))
                val_loss += loss.item() * batch_x.size(0)
        val_loss /= len(valid_loader.dataset)

        if val_loss < best_loss:
            best_loss = val_loss
            best_model_wts = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    model.load_state_dict(best_model_wts)
    return model, seq_length

def main():
    parser = argparse.ArgumentParser(description="Soft Sensor Pipeline")
    parser.add_argument("lab_data", help="Laboratory data Excel file")
    parser.add_argument("rt_data", help="Real-time data Excel file")
    parser.add_argument("-o", "--output", default="output.xlsx", help="Output Excel file")
    args = parser.parse_args()

    lab_df = pd.read_excel(args.lab_data)
    rt_df = pd.read_excel(args.rt_data)

    merged_df, time_col = align_data(lab_df, rt_df)
    target_col = get_target_col(lab_df, time_col)

    # Ensure target column is found correctly post-merge
    if target_col not in merged_df.columns:
        target_col = [c for c in merged_df.columns if target_col in c][0]

    features = perform_feature_selection(merged_df, target_col, time_col)

    X = merged_df[features].values
    y = merged_df[target_col].values
    time_series = merged_df[time_col].values

    n_samples = len(X)
    train_end = int(0.7 * n_samples)
    valid_end = int(0.85 * n_samples)

    X_train, y_train = X[:train_end], y[:train_end]
    X_valid, y_valid = X[train_end:valid_end], y[train_end:valid_end]
    X_test, y_test = X[valid_end:], y[valid_end:]

    time_test = time_series[valid_end:]

    # PredefinedSplit for GridSearchCV
    test_fold = np.zeros(train_end + (valid_end - train_end))
    test_fold[:train_end] = -1
    test_fold[train_end:] = 0
    ps = PredefinedSplit(test_fold)

    X_train_val = np.vstack((X_train, X_valid))
    y_train_val = np.concatenate((y_train, y_valid))

    # GridSearchCV Fallback
    cv_strategy = ps if len(X_valid) > 0 else KFold(n_splits=3)

    # SVR
    svr_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_param_grid = {'svr__C': [0.1, 1, 10], 'svr__gamma': ['scale', 'auto']}
    svr_search = GridSearchCV(svr_pipe, svr_param_grid, cv=cv_strategy, scoring='neg_mean_squared_error')
    svr_search.fit(X_train_val, y_train_val)
    svr_best = svr_search.best_estimator_
    svr_preds = svr_best.predict(X_test)
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5

    # PLS
    max_components = min(X_train_val.shape[1], X_train_val.shape[0])
    pls_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    pls_param_grid = {'pls__n_components': range(1, max(2, max_components + 1))}
    pls_search = GridSearchCV(pls_pipe, pls_param_grid, cv=cv_strategy, scoring='neg_mean_squared_error')
    pls_search.fit(X_train_val, y_train_val)
    pls_best = pls_search.best_estimator_
    pls_preds = pls_best.predict(X_test).flatten()
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    # LSTM
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_valid_scaled = scaler.transform(X_valid)
    X_test_scaled = scaler.transform(X_test)

    seq_length = min(5, max(1, len(X_train) // 2))
    if seq_length > 1:
        lstm_model, seq_length = train_lstm(X_train_scaled, y_train, X_valid_scaled, y_valid, seq_length=seq_length)
    else:
        lstm_model = None

    lstm_preds = np.full(len(X_test), np.nan)
    if lstm_model is not None and len(X_test) >= seq_length:
        X_test_seq, y_test_seq = create_lstm_sequences(X_test_scaled, y_test, seq_length)
        if len(X_test_seq) > 0:
            lstm_model.eval()
            with torch.no_grad():
                preds = lstm_model(torch.tensor(X_test_seq, dtype=torch.float32)).view(-1).numpy()
            lstm_preds[seq_length - 1:] = preds

    valid_lstm_idx = ~np.isnan(lstm_preds)
    if valid_lstm_idx.sum() > 0:
        lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        lstm_rmse = np.nan

    predictions_df = pd.DataFrame({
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
        predictions_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Pipeline completed successfully. Results saved to {args.output}")

if __name__ == '__main__':
    main()
