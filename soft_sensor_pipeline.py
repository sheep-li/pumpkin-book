import argparse
import pandas as pd
import numpy as np
import copy
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

def detect_time_col(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check common names
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if any(name in str(col).lower() for name in common_names):
            return col

    # Try parsing first 10 rows
    for col in df.columns:
        if df[col].dtype == object or df[col].dtype == str:
            try:
                pd.to_datetime(df[col].head(10))
                return col
            except:
                pass
    return None

def align_data(lab_df, rt_df):
    lab_time_col = detect_time_col(lab_df)
    rt_time_col = detect_time_col(rt_df)

    if lab_time_col is None or rt_time_col is None:
        raise ValueError("Could not detect time columns in one or both files.")

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(rt_time_col)

    merged_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='backward', suffixes=('', '_rt'))
    return merged_df, lab_time_col

def prepare_data(df, time_col):
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if time_col in numeric_cols:
        numeric_cols.remove(time_col)

    # Assume target is first numeric column from lab data
    target_col = numeric_cols[0]
    feature_cols = numeric_cols[1:]

    # Feature selection based on Pearson correlation
    corr_matrix = df[numeric_cols].corr()
    target_corr = corr_matrix[target_col].abs()
    selected_features = target_corr[target_corr > 0.1].index.tolist()
    if target_col in selected_features:
        selected_features.remove(target_col)

    if not selected_features:
        selected_features = feature_cols

    df = df.ffill().bfill()

    X = df[selected_features].values
    y = df[target_col].values
    time_index = df[time_col].values

    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    time_test = time_index[val_end:]

    return X_train, y_train, X_val, y_val, X_test, y_test, time_test, target_col

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def create_sequences(X, y, seq_length=10):
    xs, ys = [], []
    for i in range(len(X) - seq_length + 1):
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length - 1])
    return np.array(xs), np.array(ys)

def train_lstm(X_train, y_train, X_val, y_val, X_test, seq_length=10):
    if len(X_train) <= seq_length or len(X_val) <= seq_length or len(X_test) <= seq_length:
        return np.full(len(X_test), np.nan)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val, seq_length)
    X_test_seq, _ = create_sequences(X_test_scaled, np.zeros(len(X_test_scaled)), seq_length)

    train_dataset = TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32), torch.tensor(y_train_seq, dtype=torch.float32))
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    model = LSTMModel(input_size=X_train.shape[1])
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    best_loss = float('inf')
    best_model = None
    patience = 10
    patience_counter = 0

    X_val_tensor = torch.tensor(X_val_seq, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val_seq, dtype=torch.float32)

    for epoch in range(100):
        model.train()
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs.view(-1), batch_y.view(-1))
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_tensor)
            val_loss = criterion(val_outputs.view(-1), y_val_tensor.view(-1)).item()

        if val_loss < best_loss:
            best_loss = val_loss
            best_model = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    model.load_state_dict(best_model)
    model.eval()
    with torch.no_grad():
        test_preds = model(torch.tensor(X_test_seq, dtype=torch.float32)).numpy().flatten()

    padded_preds = np.full(len(X_test), np.nan)
    padded_preds[seq_length-1:] = test_preds
    return padded_preds

def main():
    parser = argparse.ArgumentParser(description="Soft Sensor Pipeline")
    parser.add_argument("lab_file", help="Path to laboratory data Excel file")
    parser.add_argument("rt_file", help="Path to real-time data Excel file")
    parser.add_argument("-o", "--output", default="output.xlsx", help="Output Excel file name")
    args = parser.parse_args()

    lab_df = pd.read_excel(args.lab_file)
    rt_df = pd.read_excel(args.rt_file)

    merged_df, time_col = align_data(lab_df, rt_df)

    X_train, y_train, X_val, y_val, X_test, y_test, time_test, target_col = prepare_data(merged_df, time_col)

    # Prepare CV split
    val_fold = [-1]*len(X_train) + [0]*len(X_val)
    ps = PredefinedSplit(test_fold=val_fold)
    X_cv = np.vstack((X_train, X_val))
    y_cv = np.concatenate((y_train, y_val))

    cv = ps if len(X_val) > 0 else 3

    # SVR
    svr_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_params = {'svr__C': [0.1, 1, 10], 'svr__gamma': ['scale', 'auto', 0.1, 1]}
    svr_grid = GridSearchCV(svr_pipe, svr_params, cv=cv, scoring='neg_mean_squared_error')
    svr_grid.fit(X_cv, y_cv)
    svr_preds = svr_grid.predict(X_test)
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5

    # PLS
    max_comp = min(X_cv.shape[1], X_cv.shape[0])
    pls_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    pls_params = {'pls__n_components': range(1, min(10, max_comp + 1))}
    pls_grid = GridSearchCV(pls_pipe, pls_params, cv=cv, scoring='neg_mean_squared_error')
    pls_grid.fit(X_cv, y_cv)
    pls_preds = pls_grid.predict(X_test).flatten()
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    # LSTM
    lstm_preds = train_lstm(X_train, y_train, X_val, y_val, X_test)
    valid_lstm_idx = ~np.isnan(lstm_preds)
    if np.any(valid_lstm_idx):
        lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        lstm_rmse = np.nan

    predictions_df = pd.DataFrame({
        'Timestamp': time_test,
        f'True_{target_col}': y_test,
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

if __name__ == "__main__":
    main()