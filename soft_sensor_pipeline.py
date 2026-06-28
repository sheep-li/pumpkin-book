import argparse
import pandas as pd
import numpy as np
import copy
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

def find_time_column(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    time_keywords = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if any(keyword in str(col).lower() for keyword in time_keywords):
            return col

    for col in df.select_dtypes(include=['object', 'string']).columns:
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except Exception:
            continue
    return None

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out

def create_sequences(data, target, seq_length):
    xs = []
    ys = []
    for i in range(len(data) - seq_length + 1):
        x = data[i:(i + seq_length)]
        y = target[i + seq_length - 1]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

def main():
    parser = argparse.ArgumentParser(description="Soft Sensor Pipeline")
    parser.add_argument("lab_data_file", help="Path to laboratory data xlsx file")
    parser.add_argument("rt_data_file", help="Path to real-time data xlsx file")
    parser.add_argument("-o", "--output_file", required=True, help="Path to output xlsx file")
    args = parser.parse_args()

    # Load data
    lab_df = pd.read_excel(args.lab_data_file)
    rt_df = pd.read_excel(args.rt_data_file)

    # Detect time columns
    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    if not lab_time_col or not rt_time_col:
        raise ValueError("Could not detect time column in one or both files.")

    # Convert to datetime and drop NaTs
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])
    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(by=lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(by=rt_time_col)

    # Identify target variable
    target_var = None
    for col in lab_df.columns:
        if col != lab_time_col and pd.api.types.is_numeric_dtype(lab_df[col]):
            target_var = col
            break

    if not target_var:
        raise ValueError("Could not find a numeric target variable in laboratory data.")

    # Align data
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]
    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')
    merged_df = merged_df.ffill().bfill()

    # Target and features
    y_full = merged_df[target_var].values
    X_df = merged_df[rt_cols_in_merged]

    # Feature selection (Pearson correlation)
    correlations = X_df.corrwith(merged_df[target_var])
    selected_features = correlations[correlations.abs() > 0.1].index.tolist()
    if not selected_features:
        selected_features = X_df.columns.tolist()

    X_full = X_df[selected_features].values

    # Sequential split: 70% train, 15% val, 15% test
    n = len(merged_df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    X_train, y_train = X_full[:train_end], y_full[:train_end]
    X_val, y_val = X_full[train_end:val_end], y_full[train_end:val_end]
    X_test, y_test = X_full[val_end:], y_full[val_end:]

    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))

    test_fold = np.concatenate([-1 * np.ones(len(X_train)), np.zeros(len(X_val))])
    ps = PredefinedSplit(test_fold)

    n_features = X_train_val.shape[1]
    n_samples = X_train_val.shape[0]

    # Model 1: SVR
    svr_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_params = {'svr__C': [0.1, 1.0, 10.0], 'svr__gamma': ['scale', 'auto']}
    try:
        svr_grid = GridSearchCV(svr_pipe, svr_params, cv=ps)
        svr_grid.fit(X_train_val, y_train_val)
    except ValueError:
        svr_grid = GridSearchCV(svr_pipe, svr_params, cv=3)
        svr_grid.fit(X_train_val, y_train_val)

    svr_preds = svr_grid.predict(X_test)
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5

    # Model 2: PLS
    pls_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    max_components = min(n_features, n_samples, 10)
    pls_params = {'pls__n_components': range(1, max_components + 1)}
    try:
        pls_grid = GridSearchCV(pls_pipe, pls_params, cv=ps)
        pls_grid.fit(X_train_val, y_train_val)
    except ValueError:
        pls_grid = GridSearchCV(pls_pipe, pls_params, cv=3)
        pls_grid.fit(X_train_val, y_train_val)

    pls_preds = pls_grid.predict(X_test).flatten()
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    # Model 3: LSTM
    seq_length = min(5, len(X_train))
    scaler_lstm = StandardScaler()
    X_train_val_scaled = scaler_lstm.fit_transform(X_train_val)
    X_test_scaled = scaler_lstm.transform(X_test)
    X_full_scaled = scaler_lstm.transform(X_full)

    X_train_seq, y_train_seq = create_sequences(X_train_val_scaled[:len(X_train)], y_train, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_train_val_scaled[len(X_train):], y_val, seq_length)
    X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test, seq_length)

    input_size = X_train_seq.shape[2]
    lstm_model = LSTMModel(input_size=input_size, hidden_size=32)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(lstm_model.parameters(), lr=0.01)

    train_dataset = TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32), torch.tensor(y_train_seq, dtype=torch.float32))
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=False)

    X_val_tensor = torch.tensor(X_val_seq, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val_seq, dtype=torch.float32)

    best_val_loss = float('inf')
    best_model_state = None
    patience = 10
    patience_counter = 0

    for epoch in range(100):
        lstm_model.train()
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = lstm_model(batch_x)
            loss = criterion(outputs.view(-1), batch_y.view(-1))
            loss.backward()
            optimizer.step()

        lstm_model.eval()
        with torch.no_grad():
            if len(X_val_tensor) > 0:
                val_outputs = lstm_model(X_val_tensor)
                val_loss = criterion(val_outputs.view(-1), y_val_tensor.view(-1)).item()
            else:
                val_loss = loss.item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = copy.deepcopy(lstm_model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    if best_model_state:
        lstm_model.load_state_dict(best_model_state)

    lstm_model.eval()
    with torch.no_grad():
        if len(X_test_seq) > 0:
            test_outputs = lstm_model(torch.tensor(X_test_seq, dtype=torch.float32))
            lstm_preds_seq = test_outputs.view(-1).numpy()
        else:
            lstm_preds_seq = np.array([])

    lstm_preds = np.full(len(y_test), np.nan)
    if len(lstm_preds_seq) > 0:
        lstm_preds[seq_length - 1:] = lstm_preds_seq

    valid_lstm_idx = ~np.isnan(lstm_preds)
    if valid_lstm_idx.sum() > 0:
        lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        lstm_rmse = np.nan

    # Export Results
    test_timestamps = merged_df[lab_time_col].iloc[val_end:].values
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

    with pd.ExcelWriter(args.output_file) as writer:
        preds_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Results saved to {args.output_file}")

if __name__ == "__main__":
    main()
