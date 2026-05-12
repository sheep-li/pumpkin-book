import argparse
import numpy as np
import pandas as pd
import copy
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, PredefinedSplit, KFold
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

def detect_time_column(df):
    common_headers = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in common_headers:
            return col
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except Exception:
            continue
    return None

def align_data(lab_df, rt_df, lab_time_col, rt_time_col):
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    merged_df = pd.merge_asof(
        lab_df, rt_df,
        left_on=lab_time_col, right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    rt_cols = [c for c in rt_df.columns if c != rt_time_col]
    rt_cols_in_merged = []
    for c in rt_cols:
        if c in lab_df.columns:
            rt_cols_in_merged.append(c + '_rt')
        else:
            rt_cols_in_merged.append(c)
    rt_cols_to_check = [c for c in rt_cols_in_merged if c in merged_df.columns]

    if len(rt_cols_to_check) > 0:
        merged_df = merged_df.dropna(subset=rt_cols_to_check, how='all')

    return merged_df

class SlidingWindowDataset(torch.utils.data.Dataset):
    def __init__(self, x, y, seq_length):
        self.x = []
        self.y = []
        for i in range(len(x) - seq_length + 1):
            self.x.append(x[i:i+seq_length])
            self.y.append(y[i+seq_length-1])
        if len(self.x) > 0:
            self.x = torch.tensor(np.array(self.x), dtype=torch.float32)
            self.y = torch.tensor(np.array(self.y), dtype=torch.float32)
        else:
            self.x = torch.empty((0, seq_length, x.shape[1]), dtype=torch.float32)
            self.y = torch.empty((0,), dtype=torch.float32)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def run_pipeline(lab_file, rt_file, output_file):
    lab_df = pd.read_excel(lab_file)
    rt_df = pd.read_excel(rt_file)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)
    if not lab_time_col or not rt_time_col:
        raise ValueError("Could not detect time columns in one or both files.")

    merged_df = align_data(lab_df, rt_df, lab_time_col, rt_time_col)
    merged_df = merged_df.ffill().bfill()

    target_col = [c for c in lab_df.columns if c != lab_time_col][0]

    n = len(merged_df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = merged_df.iloc[:train_end]
    val_df = merged_df.iloc[train_end:val_end]
    test_df = merged_df.iloc[val_end:]

    numeric_train = train_df.select_dtypes(include=[np.number])
    target_series = numeric_train[target_col]

    selected_features = []
    for col in numeric_train.columns:
        if col in [target_col, lab_time_col, rt_time_col]:
            continue
        corr = target_series.corr(numeric_train[col])
        if pd.notna(corr) and abs(corr) > 0.1:
            selected_features.append(col)

    if not selected_features:
        selected_features = [c for c in numeric_train.columns if c not in [target_col, lab_time_col, rt_time_col]]

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))

    test_fold = np.concatenate([-1 * np.ones(len(X_train)), np.zeros(len(X_val))])
    ps = PredefinedSplit(test_fold)
    cv_strategy = ps if len(X_val) > 0 else KFold(n_splits=3)

    svr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_param_grid = {'svr__C': [0.1, 1, 10], 'svr__gamma': ['scale', 'auto']}
    try:
        svr_grid = GridSearchCV(svr_pipeline, svr_param_grid, cv=cv_strategy, scoring='neg_mean_squared_error')
        svr_grid.fit(X_train_val, y_train_val)
    except ValueError:
        svr_grid = GridSearchCV(svr_pipeline, svr_param_grid, cv=KFold(n_splits=3), scoring='neg_mean_squared_error')
        svr_grid.fit(X_train_val, y_train_val)
    best_svr = svr_grid.best_estimator_

    svr_preds = best_svr.predict(X_test)
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5

    max_components = min(X_train_val.shape[1], X_train_val.shape[0])
    pls_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    pls_param_grid = {'pls__n_components': range(1, max_components + 1)}
    try:
        pls_grid = GridSearchCV(pls_pipeline, pls_param_grid, cv=cv_strategy, scoring='neg_mean_squared_error')
        pls_grid.fit(X_train_val, y_train_val)
    except ValueError:
        pls_grid = GridSearchCV(pls_pipeline, pls_param_grid, cv=KFold(n_splits=3), scoring='neg_mean_squared_error')
        pls_grid.fit(X_train_val, y_train_val)
    best_pls = pls_grid.best_estimator_

    pls_preds = best_pls.predict(X_test).flatten()
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    best_lstm_model = None
    best_val_loss = float('inf')
    best_seq_length = 3

    seq_lengths = [2, 3]
    hidden_sizes = [16, 32]
    learning_rates = [0.01, 0.001]

    for seq_len in seq_lengths:
        if len(X_train_scaled) < seq_len or len(X_val_scaled) < seq_len:
            continue

        train_dataset = SlidingWindowDataset(X_train_scaled, y_train, seq_len)
        val_dataset = SlidingWindowDataset(X_val_scaled, y_val, seq_len)
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

        for hidden_size in hidden_sizes:
            for lr in learning_rates:
                model = LSTMModel(input_size=X_train.shape[1], hidden_size=hidden_size)
                criterion = nn.MSELoss()
                optimizer = torch.optim.Adam(model.parameters(), lr=lr)

                epochs = 15
                model_best_val_loss = float('inf')
                best_model_state = None

                for epoch in range(epochs):
                    model.train()
                    for x_batch, y_batch in train_loader:
                        optimizer.zero_grad()
                        outputs = model(x_batch).view(-1)
                        loss = criterion(outputs, y_batch.view(-1))
                        loss.backward()
                        optimizer.step()

                    model.eval()
                    val_loss = 0
                    with torch.no_grad():
                        for x_batch, y_batch in val_loader:
                            outputs = model(x_batch).view(-1)
                            batch_loss = criterion(outputs, y_batch.view(-1))
                            val_loss += batch_loss.item()
                    if len(val_loader) > 0:
                        val_loss /= len(val_loader)
                    else:
                        val_loss = float('inf')

                    if val_loss < model_best_val_loss:
                        model_best_val_loss = val_loss
                        best_model_state = copy.deepcopy(model.state_dict())

                if model_best_val_loss < best_val_loss and best_model_state is not None:
                    best_val_loss = model_best_val_loss
                    best_lstm_model = LSTMModel(input_size=X_train.shape[1], hidden_size=hidden_size)
                    best_lstm_model.load_state_dict(best_model_state)
                    best_seq_length = seq_len

    if best_lstm_model is not None and len(X_test_scaled) >= best_seq_length:
        test_dataset = SlidingWindowDataset(X_test_scaled, y_test, best_seq_length)
        test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
        best_lstm_model.eval()
        lstm_preds = []
        with torch.no_grad():
            for x_batch, _ in test_loader:
                outputs = best_lstm_model(x_batch).view(-1)
                lstm_preds.extend(outputs.numpy())
        lstm_preds = np.array(lstm_preds)
        pad_size = best_seq_length - 1
        lstm_preds_padded = np.concatenate((np.full(pad_size, np.nan), lstm_preds))
        valid_lstm_idx = ~np.isnan(lstm_preds_padded)
        lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds_padded[valid_lstm_idx]) ** 0.5
    else:
        lstm_preds_padded = np.full(len(y_test), np.nan)
        lstm_rmse = np.nan

    test_results_df = test_df.copy()
    test_results_df['SVR_Pred'] = svr_preds
    test_results_df['PLS_Pred'] = pls_preds
    test_results_df['LSTM_Pred'] = lstm_preds_padded

    metrics = {
        'Model': ['SVR', 'PLS', 'LSTM'],
        'RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    }
    metrics_df = pd.DataFrame(metrics)

    with pd.ExcelWriter(output_file) as writer:
        test_results_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('lab_file', help='Laboratory data file (.xlsx)')
    parser.add_argument('rt_file', help='Real-time data file (.xlsx)')
    parser.add_argument('-o', '--output', dest='output_file', required=True, help='Output file (.xlsx)')
    args = parser.parse_args()

    run_pipeline(args.lab_file, args.rt_file, args.output_file)
