import argparse
import pandas as pd
import numpy as np
import copy
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import PredefinedSplit, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
import torch.optim as optim

def find_time_column(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    time_keywords = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if any(kw in str(col).lower() for kw in time_keywords):
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except Exception:
                pass

    for col in df.columns:
        if df[col].dtype != 'object' and not pd.api.types.is_numeric_dtype(df[col]):
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except Exception:
                pass
    raise ValueError("Could not automatically detect time column.")

def align_data(lab_df, rt_df):
    lab_time = find_time_column(lab_df)
    rt_time = find_time_column(rt_df)

    lab_df = lab_df.dropna(subset=[lab_time]).sort_values(by=lab_time)
    rt_df = rt_df.dropna(subset=[rt_time]).sort_values(by=rt_time)

    merged_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time, right_on=rt_time, direction='backward', suffixes=('', '_rt'))

    rt_cols = [c for c in rt_df.columns if c != rt_time]
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time else c for c in rt_cols]

    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')
    merged_df = merged_df.ffill().bfill()

    return merged_df, lab_time, rt_cols_in_merged

def select_features(df, target_col, feature_cols, threshold=0.1):
    correlations = df[feature_cols].apply(lambda x: x.corr(df[target_col]))
    selected_features = correlations[abs(correlations) > threshold].index.tolist()
    if not selected_features:
        selected_features = feature_cols
    return selected_features

def create_lstm_sequences(data, target, seq_length):
    xs = []
    ys = []
    for i in range(len(data) - seq_length + 1):
        x = data[i:(i + seq_length)]
        y = target[i + seq_length - 1]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

class SimpleLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(SimpleLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def tune_lstm(X_train, y_train, X_val, y_val, seq_length):
    X_train_seq, y_train_seq = create_lstm_sequences(X_train, y_train, seq_length)
    X_val_seq, y_val_seq = create_lstm_sequences(X_val, y_val, seq_length)

    X_train_t = torch.tensor(X_train_seq, dtype=torch.float32)
    y_train_t = torch.tensor(y_train_seq, dtype=torch.float32)
    X_val_t = torch.tensor(X_val_seq, dtype=torch.float32)
    y_val_t = torch.tensor(y_val_seq, dtype=torch.float32)

    best_loss = float('inf')
    best_model = None
    best_params = {}

    for hidden_size in [16, 32]:
        for lr in [0.01, 0.001]:
            model = SimpleLSTM(input_size=X_train.shape[1], hidden_size=hidden_size)
            criterion = nn.MSELoss()
            optimizer = optim.Adam(model.parameters(), lr=lr)

            epochs = 50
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

            if val_loss < best_loss:
                best_loss = val_loss
                best_model = copy.deepcopy(model)
                best_params = {'hidden_size': hidden_size, 'lr': lr}

    return best_model

def main():
    parser = argparse.ArgumentParser(description="Soft Sensor Pipeline")
    parser.add_argument("lab_data", help="Laboratory data file (.xlsx)")
    parser.add_argument("rt_data", help="Real-time data file (.xlsx)")
    parser.add_argument("-o", "--output", default="output_file.xlsx", help="Output file (.xlsx)")
    args = parser.parse_args()

    lab_df = pd.read_excel(args.lab_data)
    rt_df = pd.read_excel(args.rt_data)

    merged_df, time_col, rt_cols = align_data(lab_df, rt_df)

    numeric_lab_cols = [c for c in lab_df.columns if pd.api.types.is_numeric_dtype(lab_df[c]) and c != time_col]
    target_col = numeric_lab_cols[0]

    selected_features = select_features(merged_df, target_col, rt_cols)

    n = len(merged_df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = merged_df.iloc[:train_end]
    val_df = merged_df.iloc[train_end:val_end]
    test_df = merged_df.iloc[val_end:]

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

    svr_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_param_grid = {'svr__C': [0.1, 1, 10], 'svr__gamma': ['scale', 'auto']}
    try:
        svr_grid = GridSearchCV(svr_pipe, svr_param_grid, cv=ps)
        svr_grid.fit(X_train_val, y_train_val)
    except ValueError:
        svr_grid = GridSearchCV(svr_pipe, svr_param_grid, cv=3)
        svr_grid.fit(X_train_val, y_train_val)
    svr_preds = svr_grid.predict(X_test)

    pls_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    max_comp = min(X_train_val.shape[1], X_train_val.shape[0])
    if max_comp > 1:
        pls_param_grid = {'pls__n_components': range(1, max_comp + 1)}
    else:
        pls_param_grid = {'pls__n_components': [1]}

    try:
        pls_grid = GridSearchCV(pls_pipe, pls_param_grid, cv=ps)
        pls_grid.fit(X_train_val, y_train_val)
    except ValueError:
        pls_grid = GridSearchCV(pls_pipe, pls_param_grid, cv=3)
        pls_grid.fit(X_train_val, y_train_val)
    pls_preds = pls_grid.predict(X_test).flatten()

    seq_length = min(3, len(X_train))
    if seq_length > 0:
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        X_test_scaled = scaler.transform(X_test)

        best_lstm = tune_lstm(X_train_scaled, y_train, X_val_scaled, y_val, seq_length)

        X_test_seq, _ = create_lstm_sequences(X_test_scaled, y_test, seq_length)
        if len(X_test_seq) > 0:
            X_test_t = torch.tensor(X_test_seq, dtype=torch.float32)
            best_lstm.eval()
            with torch.no_grad():
                lstm_raw_preds = best_lstm(X_test_t).view(-1).numpy()
            lstm_preds = np.concatenate((np.full(seq_length - 1, np.nan), lstm_raw_preds))
        else:
            lstm_preds = np.full(len(y_test), np.nan)
    else:
        lstm_preds = np.full(len(y_test), np.nan)

    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    valid_lstm_idx = ~np.isnan(lstm_preds)
    if valid_lstm_idx.sum() > 0:
        lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        lstm_rmse = np.nan

    results_df = pd.DataFrame({
        'Time': test_df[time_col],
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
        results_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Results saved to {args.output}")

if __name__ == "__main__":
    main()
