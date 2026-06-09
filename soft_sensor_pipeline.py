import argparse
import pandas as pd
import numpy as np
import openpyxl
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, PredefinedSplit
import copy
import warnings
warnings.filterwarnings('ignore')

def detect_time_col(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
    common_headers = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if any(h in str(col).lower() for h in common_headers):
            return col
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in df.columns:
        if col not in numeric_cols:
            try:
                pd.to_datetime(df[col].head(10))
                return col
            except Exception:
                pass
    return None

def align_data(lab_df, rt_df):
    lab_time_col = detect_time_col(lab_df)
    rt_time_col = detect_time_col(rt_df)

    if not lab_time_col or not rt_time_col:
        raise ValueError("Could not detect time columns in the dataframes.")

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(by=lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(by=rt_time_col)

    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]

    merged_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='backward', suffixes=('', '_rt'))

    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]

    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')
    merged_df = merged_df.ffill().bfill()

    return merged_df, lab_time_col

def create_lstm_dataset(X, y, seq_length):
    Xs, ys = [], []
    for i in range(len(X) - seq_length + 1):
        Xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length - 1])
    return np.array(Xs), np.array(ys)

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def train_lstm(X_train, y_train, X_val, y_val, seq_length, hidden_size, lr, epochs=100, patience=10):
    X_train_seq, y_train_seq = create_lstm_dataset(X_train, y_train, seq_length)
    X_val_seq, y_val_seq = create_lstm_dataset(X_val, y_val, seq_length)

    if len(X_train_seq) == 0 or len(X_val_seq) == 0:
        return None, float('inf')

    train_dataset = TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32), torch.tensor(y_train_seq, dtype=torch.float32))
    val_dataset = TensorDataset(torch.tensor(X_val_seq, dtype=torch.float32), torch.tensor(y_val_seq, dtype=torch.float32))

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    model = LSTMModel(input_size=X_train.shape[1], hidden_size=hidden_size)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_loss = float('inf')
    best_model = None
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs.view(-1), y_batch.view(-1))
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                outputs = model(X_batch)
                loss = criterion(outputs.view(-1), y_batch.view(-1))
                val_loss += loss.item()

        val_loss /= len(val_loader)

        if val_loss < best_loss:
            best_loss = val_loss
            best_model = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            break

    model.load_state_dict(best_model)
    return model, best_loss

def main():
    parser = argparse.ArgumentParser(description="Soft Sensor Data Pipeline")
    parser.add_argument("lab_data_file", help="Path to laboratory data Excel file")
    parser.add_argument("rt_data_file", help="Path to real-time data Excel file")
    parser.add_argument("-o", "--output", default="output.xlsx", help="Path to output Excel file")
    args = parser.parse_args()

    lab_df = pd.read_excel(args.lab_data_file)
    rt_df = pd.read_excel(args.rt_data_file)

    merged_df, time_col = align_data(lab_df, rt_df)

    # Assume target variable is the first numeric column from lab_df not being time
    numeric_lab_cols = lab_df.select_dtypes(include=[np.number]).columns
    target_col = None
    for col in numeric_lab_cols:
        if col != time_col:
            target_col = col
            break

    if not target_col:
        raise ValueError("Could not find a numeric target column in laboratory data.")

    n = len(merged_df)
    train_end = int(0.7 * n)
    val_end = int(0.85 * n)

    train_df = merged_df.iloc[:train_end]
    val_df = merged_df.iloc[train_end:val_end]
    test_df = merged_df.iloc[val_end:]

    numeric_cols = train_df.select_dtypes(include=[np.number]).columns
    features = [c for c in numeric_cols if c != target_col and c != time_col]

    selected_features = []
    for f in features:
        corr = train_df[f].corr(train_df[target_col])
        if pd.notna(corr) and abs(corr) > 0.1:
            selected_features.append(f)

    if not selected_features:
        selected_features = features

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))
    test_fold = np.concatenate([-1 * np.ones(len(X_train)), np.zeros(len(X_val))])

    try:
        ps = PredefinedSplit(test_fold)
        cv_strategy = ps
    except Exception:
        cv_strategy = 3

    if len(X_val) == 0:
        cv_strategy = 3

    # SVR
    svr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto', 0.1, 0.01]
    }
    svr_grid = GridSearchCV(svr_pipeline, svr_param_grid, cv=cv_strategy, scoring='neg_mean_squared_error')
    svr_grid.fit(X_train_val, y_train_val)
    svr_preds = svr_grid.predict(X_test)
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5

    # PLS
    max_components = min(len(selected_features), len(X_train_val))
    if max_components < 1:
        max_components = 1

    pls_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    pls_param_grid = {
        'pls__n_components': range(1, max_components + 1)
    }
    pls_grid = GridSearchCV(pls_pipeline, pls_param_grid, cv=cv_strategy, scoring='neg_mean_squared_error')
    pls_grid.fit(X_train_val, y_train_val)
    pls_preds = pls_grid.predict(X_test).flatten()
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    # LSTM
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    seq_lengths = [3, 5]
    hidden_sizes = [16, 32]
    lrs = [0.01, 0.001]

    best_lstm_model = None
    best_lstm_loss = float('inf')
    best_seq_length = 3

    for seq_len in seq_lengths:
        for hidden_size in hidden_sizes:
            for lr in lrs:
                model, loss = train_lstm(X_train_scaled, y_train, X_val_scaled, y_val, seq_len, hidden_size, lr)
                if loss < best_lstm_loss:
                    best_lstm_loss = loss
                    best_lstm_model = model
                    best_seq_length = seq_len

    X_test_seq, y_test_seq = create_lstm_dataset(X_test_scaled, y_test, best_seq_length)
    if best_lstm_model is not None and len(X_test_seq) > 0:
        best_lstm_model.eval()
        with torch.no_grad():
            lstm_preds_seq = best_lstm_model(torch.tensor(X_test_seq, dtype=torch.float32)).view(-1).numpy()
        lstm_preds = np.concatenate((np.full(best_seq_length - 1, np.nan), lstm_preds_seq))

        valid_lstm_idx = ~np.isnan(lstm_preds)
        if np.sum(valid_lstm_idx) > 0:
            lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
        else:
            lstm_rmse = np.nan
    else:
        lstm_preds = np.full(len(X_test), np.nan)
        lstm_rmse = np.nan

    predictions_df = pd.DataFrame({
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

    with pd.ExcelWriter(args.output, engine='openpyxl') as writer:
        predictions_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Pipeline execution completed successfully. Output saved to {args.output}")

if __name__ == "__main__":
    main()
