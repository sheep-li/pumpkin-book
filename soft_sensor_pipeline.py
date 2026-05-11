import argparse
import pandas as pd
import numpy as np
import copy
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as torch_nn
from torch.utils.data import TensorDataset, DataLoader

def detect_time_column(df):
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # Try parsing the first 10 rows
    for col in df.columns:
        if df[col].dtype in [np.float64, np.int64]:
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except:
            pass
    raise ValueError("Could not detect time column")

def align_data(lab_data, rt_data):
    lab_time = detect_time_column(lab_data)
    rt_time = detect_time_column(rt_data)

    lab_data[lab_time] = pd.to_datetime(lab_data[lab_time])
    rt_data[rt_time] = pd.to_datetime(rt_data[rt_time])

    lab_data = lab_data.dropna(subset=[lab_time]).sort_values(lab_time)
    rt_data = rt_data.dropna(subset=[rt_time]).sort_values(rt_time)

    aligned = pd.merge_asof(
        lab_data, rt_data,
        left_on=lab_time, right_on=rt_time,
        direction='backward',
        suffixes=('', '_rt')
    )

    rt_cols_to_check = [c for c in rt_data.columns if c != rt_time]
    # In case time columns had the same name, the merge unifies them or suffixes the right one
    if rt_time == lab_time:
        rt_cols_to_check = [c + '_rt' if c + '_rt' in aligned.columns else c for c in rt_cols_to_check]

    if len(rt_cols_to_check) > 0:
        aligned = aligned.dropna(subset=rt_cols_to_check, how='all')
    return aligned, lab_time

def select_features(X_train, y_train):
    numeric_X = X_train.select_dtypes(include=[np.number])
    correlations = numeric_X.corrwith(y_train)
    selected_features = correlations[correlations.abs() > 0.1].index.tolist()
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

class LSTMModel(torch_nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.lstm = torch_nn.LSTM(input_size, hidden_size, batch_first=True)
        self.linear = torch_nn.Linear(hidden_size, 1)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        out = self.linear(lstm_out[:, -1, :])
        return out

def train_lstm(X_train, y_train, X_val, y_val, input_size, seq_length=3, hidden_size=32, lr=0.01, epochs=100):
    X_train_seq, y_train_seq = create_sequences(X_train, y_train, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val, y_val, seq_length)

    train_dataset = TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32), torch.tensor(y_train_seq, dtype=torch.float32))
    val_dataset = TensorDataset(torch.tensor(X_val_seq, dtype=torch.float32), torch.tensor(y_val_seq, dtype=torch.float32))

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

    model = LSTMModel(input_size, hidden_size)
    criterion = torch_nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_loss = float('inf')
    best_model = None

    for epoch in range(epochs):
        model.train()
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs.view(-1), batch_y.view(-1))
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                outputs = model(batch_X)
                val_loss += criterion(outputs.view(-1), batch_y.view(-1)).item()
        val_loss /= len(val_loader)

        if val_loss < best_loss:
            best_loss = val_loss
            best_model = copy.deepcopy(model)

    return best_model, seq_length

def predict_lstm(model, X_test, seq_length):
    # Padding sequences for valid indices
    if len(X_test) < seq_length:
         return np.full(len(X_test), np.nan)
    X_test_seq = []
    for i in range(len(X_test) - seq_length + 1):
        x = X_test[i:(i + seq_length)]
        X_test_seq.append(x)
    X_test_seq = np.array(X_test_seq)

    model.eval()
    with torch.no_grad():
        preds = model(torch.tensor(X_test_seq, dtype=torch.float32)).numpy().flatten()

    padded_preds = np.full(len(X_test), np.nan)
    padded_preds[seq_length - 1:] = preds
    return padded_preds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('lab_file', type=str)
    parser.add_argument('rt_file', type=str)
    parser.add_argument('-o', '--output', type=str, required=True)
    args = parser.parse_args()

    lab_data = pd.read_excel(args.lab_file)
    rt_data = pd.read_excel(args.rt_file)

    aligned_data, time_col = align_data(lab_data, rt_data)

    # Assume lab data has the target. The target is the only numeric column in lab data that is not time.
    numeric_lab = lab_data.select_dtypes(include=[np.number])
    target_cols = [c for c in numeric_lab.columns if c != time_col]
    if not target_cols:
         raise ValueError("No target column found in lab data")
    target_col = target_cols[0]

    # Forward/backward fill aligned data to handle missing values except target
    aligned_data = aligned_data.sort_values(time_col)

    # Filter features from real-time data
    rt_cols = [c for c in rt_data.columns if c != time_col]
    if time_col in rt_cols:
         rt_cols.remove(time_col)

    rt_cols_aligned = []
    for c in rt_cols:
         if c in aligned_data.columns:
              rt_cols_aligned.append(c)
         elif c + '_rt' in aligned_data.columns:
              rt_cols_aligned.append(c + '_rt')

    features = rt_cols_aligned

    aligned_data[features] = aligned_data[features].ffill().bfill()

    # Drop rows with NaN in target
    aligned_data = aligned_data.dropna(subset=[target_col])

    n = len(aligned_data)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_data = aligned_data.iloc[:train_end]
    val_data = aligned_data.iloc[train_end:val_end]
    test_data = aligned_data.iloc[val_end:]

    print(f"Data shapes: train {train_data.shape}, val {val_data.shape}, test {test_data.shape}")

    X_train = train_data[features]
    y_train = train_data[target_col]

    selected_features = select_features(X_train, y_train)
    if not selected_features:
        selected_features = features

    X_train = train_data[selected_features]
    X_val = val_data[selected_features]
    y_val = val_data[target_col]
    X_test = test_data[selected_features]
    y_test = test_data[target_col]

    X_train_val = pd.concat([X_train, X_val])
    y_train_val = pd.concat([y_train, y_val])

    test_fold = np.concatenate([np.full(len(X_train), -1), np.zeros(len(X_val))])
    ps = PredefinedSplit(test_fold)

    # SVR
    svr_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto'],
        'svr__kernel': ['rbf', 'linear']
    }
    # If PredefinedSplit fails because of no splits (e.g., all -1s by mistake or small dataset)
    # fall back to standard 3-fold CV if there are enough samples, otherwise use 2-fold.
    cv_strategy = ps if len(X_val) > 0 else (3 if len(X_train_val) >= 3 else 2)
    svr_grid = GridSearchCV(svr_pipe, svr_param_grid, cv=cv_strategy, scoring='neg_root_mean_squared_error')
    svr_grid.fit(X_train_val, y_train_val)
    svr_best = svr_grid.best_estimator_
    svr_preds = svr_best.predict(X_test)
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5

    # PLS
    n_features = X_train_val.shape[1]
    n_samples = len(X_train)
    max_components = min(n_features, n_samples, 10)
    if max_components < 1:
        max_components = 1

    pls_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    pls_param_grid = {
        'pls__n_components': range(1, max_components + 1)
    }
    pls_grid = GridSearchCV(pls_pipe, pls_param_grid, cv=cv_strategy, scoring='neg_root_mean_squared_error')
    pls_grid.fit(X_train_val, y_train_val)
    pls_best = pls_grid.best_estimator_
    pls_preds = pls_best.predict(X_test).flatten()
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    # LSTM
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    best_lstm_model = None
    best_lstm_rmse = float('inf')
    best_seq_len = 3

    for seq_len in [3, 5]:
        for hidden_sz in [16, 32]:
            for lr in [0.01, 0.001]:
                model, s_len = train_lstm(X_train_scaled, y_train.values, X_val_scaled, y_val.values,
                                        input_size=len(selected_features), seq_length=seq_len, hidden_size=hidden_sz, lr=lr, epochs=50)

                # evaluate on val
                val_preds = predict_lstm(model, X_val_scaled, s_len)
                valid_idx = ~np.isnan(val_preds)
                if np.sum(valid_idx) > 0:
                     rmse = mean_squared_error(y_val.values[valid_idx], val_preds[valid_idx]) ** 0.5
                     if rmse < best_lstm_rmse:
                         best_lstm_rmse = rmse
                         best_lstm_model = model
                         best_seq_len = s_len

    lstm_preds = predict_lstm(best_lstm_model, X_test_scaled, best_seq_len)
    valid_lstm_idx = ~np.isnan(lstm_preds)
    lstm_rmse = np.nan
    if np.sum(valid_lstm_idx) > 0:
        lstm_rmse = mean_squared_error(y_test.values[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5

    results_df = pd.DataFrame({
        'Time': test_data[time_col],
        'Actual': y_test,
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

    print(f"Pipeline complete. Results saved to {args.output}")

if __name__ == '__main__':
    main()
