import argparse
import numpy as np
import pandas as pd
import copy
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, PredefinedSplit
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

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
            except:
                pass

    for col in df.columns:
        if df[col].dtype != 'object':
            continue
        try:
            sample = df[col].dropna().head(10)
            if len(sample) > 0:
                pd.to_datetime(sample)
                df[col] = pd.to_datetime(df[col])
                return col
        except:
            pass

    raise ValueError("Could not automatically detect time column.")

def align_data(lab_df, rt_df):
    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(by=lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(by=rt_time_col)

    merged = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='backward', suffixes=('', '_rt'))

    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]
    rt_cols_in_merged = [c for c in rt_cols_in_merged if c in merged.columns]

    if rt_cols_in_merged:
        merged = merged.dropna(subset=rt_cols_in_merged, how='all')

    merged = merged.ffill().bfill()
    return merged, lab_time_col

def create_sequences(X, y, seq_length):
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

def train_lstm(X_train, y_train, X_val, y_val, input_size, seq_length, hidden_size, lr, epochs=100, patience=10):
    X_train_seq, y_train_seq = create_sequences(X_train, y_train, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val, y_val, seq_length)

    if len(X_train_seq) == 0 or len(X_val_seq) == 0:
        return None, float('inf')

    train_dataset = TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32), torch.tensor(y_train_seq, dtype=torch.float32))
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    val_dataset = TensorDataset(torch.tensor(X_val_seq, dtype=torch.float32), torch.tensor(y_val_seq, dtype=torch.float32))
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    model = LSTMModel(input_size, hidden_size)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_loss = float('inf')
    best_model = None
    epochs_no_improve = 0

    for epoch in range(epochs):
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
            for batch_x, batch_y in val_loader:
                outputs = model(batch_x)
                loss = criterion(outputs.view(-1), batch_y.view(-1))
                val_loss += loss.item() * batch_x.size(0)
        val_loss /= len(val_dataset)

        if val_loss < best_loss:
            best_loss = val_loss
            best_model = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    if best_model is not None:
        model.load_state_dict(best_model)
    return model, best_loss

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("lab_data_file", help="Path to laboratory data (.xlsx)")
    parser.add_argument("rt_data_file", help="Path to real-time data (.xlsx)")
    parser.add_argument("-o", "--output", dest="output_file", required=True, help="Output file path (.xlsx)")
    args = parser.parse_args()

    lab_df = pd.read_excel(args.lab_data_file)
    rt_df = pd.read_excel(args.rt_data_file)

    # Align data
    df, time_col = align_data(lab_df, rt_df)

    lab_time_col_orig = find_time_column(lab_df)
    lab_cols = [c for c in lab_df.columns if c != lab_time_col_orig]
    target_col = lab_cols[0] if len(lab_cols) > 0 else df.columns[-1]

    n = len(df)
    train_end = int(0.7 * n)
    val_end = int(0.85 * n)

    train_df = df.iloc[:train_end]

    # Feature Selection on Train Set
    numeric_train = train_df.select_dtypes(include=[np.number])
    if target_col not in numeric_train.columns:
        train_df.loc[:, target_col] = pd.to_numeric(train_df[target_col], errors='coerce')
        df[target_col] = pd.to_numeric(df[target_col], errors='coerce')
        numeric_train = train_df.select_dtypes(include=[np.number])

    df = df.dropna(subset=[target_col])
    train_end = int(0.7 * len(df))
    val_end = int(0.85 * len(df))
    train_df = df.iloc[:train_end]
    numeric_train = train_df.select_dtypes(include=[np.number])

    correlations = numeric_train.corr()[target_col].abs()
    selected_features = correlations[correlations > 0.1].index.tolist()
    if target_col in selected_features:
        selected_features.remove(target_col)
    if time_col in selected_features:
        selected_features.remove(time_col)

    if not selected_features:
        print("No features selected with correlation > 0.1. Using top 5 numeric features.")
        correlations = correlations.drop(target_col, errors='ignore').drop(time_col, errors='ignore')
        selected_features = correlations.sort_values(ascending=False).head(5).index.tolist()

    X = df[selected_features].values
    y = df[target_col].values

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    split_index = [-1] * len(X_train) + [0] * len(X_val)
    X_cv = np.vstack((X_train, X_val))
    y_cv = np.concatenate((y_train, y_val))
    pds = PredefinedSplit(test_fold=split_index)
    cv_strategy = pds if len(X_val) > 0 else 3

    # SVR
    svr_pipe = Pipeline([('scaler', StandardScaler()), ('svr', SVR())])
    svr_params = {
        'svr__C': [0.1, 1.0, 10.0],
        'svr__gamma': ['scale', 'auto']
    }
    svr_grid = GridSearchCV(svr_pipe, svr_params, cv=cv_strategy, scoring='neg_mean_squared_error')
    svr_grid.fit(X_cv, y_cv)
    best_svr = svr_grid.best_estimator_
    svr_preds = best_svr.predict(X_test)

    # PLS
    pls_pipe = Pipeline([('scaler', StandardScaler()), ('pls', PLSRegression())])
    max_components = max(1, min(len(selected_features), len(X_cv)))
    pls_params = {
        'pls__n_components': range(1, max_components + 1)
    }
    pls_grid = GridSearchCV(pls_pipe, pls_params, cv=cv_strategy, scoring='neg_mean_squared_error')
    pls_grid.fit(X_cv, y_cv)
    best_pls = pls_grid.best_estimator_
    pls_preds = best_pls.predict(X_test).flatten()

    # LSTM
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    seq_lengths = [3, 5]
    hidden_sizes = [16, 32]
    lrs = [0.01, 0.001]

    best_lstm_loss = float('inf')
    best_lstm_model = None
    best_seq_length = 3

    for seq_len in seq_lengths:
        for hidden in hidden_sizes:
            for lr in lrs:
                model, loss = train_lstm(X_train_scaled, y_train, X_val_scaled, y_val, len(selected_features), seq_len, hidden, lr)
                if loss < best_lstm_loss and model is not None:
                    best_lstm_loss = loss
                    best_lstm_model = model
                    best_seq_length = seq_len

    X_test_seq, _ = create_sequences(X_test_scaled, y_test, best_seq_length)
    if len(X_test_seq) > 0 and best_lstm_model is not None:
        best_lstm_model.eval()
        with torch.no_grad():
            lstm_preds_raw = best_lstm_model(torch.tensor(X_test_seq, dtype=torch.float32)).numpy().flatten()
        pad = np.full(best_seq_length - 1, np.nan)
        lstm_preds = np.concatenate((pad, lstm_preds_raw))
    else:
        lstm_preds = np.full(len(y_test), np.nan)

    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    valid_lstm_idx = ~np.isnan(lstm_preds)
    if valid_lstm_idx.sum() > 0:
        lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        lstm_rmse = float('nan')

    test_time = df[time_col].iloc[val_end:].values

    preds_df = pd.DataFrame({
        'Timestamp': test_time,
        'True_Target': y_test,
        'SVR_Pred': svr_preds,
        'PLS_Pred': pls_preds,
        'LSTM_Pred': lstm_preds
    })

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output_file) as writer:
        preds_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Pipeline finished successfully. Results saved to {args.output_file}")

if __name__ == "__main__":
    main()
