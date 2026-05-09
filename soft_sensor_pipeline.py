import argparse
import pandas as pd
import numpy as np
import copy
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import PredefinedSplit, GridSearchCV
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

def parse_args():
    parser = argparse.ArgumentParser(description="Soft Sensor Pipeline")
    parser.add_argument("lab_data", type=str, help="Path to laboratory data xlsx file")
    parser.add_argument("rt_data", type=str, help="Path to real-time data xlsx file")
    parser.add_argument("-o", "--output", type=str, default="output.xlsx", help="Path to output xlsx file")
    return parser.parse_args()

def detect_time_column(df):
    common_headers = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in common_headers:
            return col

    # Try parsing first 10 rows
    for col in df.columns:
        if df[col].dtype in [np.float64, np.int64, int, float]:
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except:
            pass
    raise ValueError("Could not automatically detect time column.")

def align_data(lab_df, rt_df):
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(by=lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(by=rt_time_col)

    # Merge using merge_asof
    merged_df = pd.merge_asof(
        lab_df, rt_df,
        left_on=lab_time_col, right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    rt_cols_to_check = [col for col in rt_df.columns if col != rt_time_col and f"{col}_rt" not in merged_df.columns]
    rt_cols_to_check.extend([f"{col}_rt" for col in rt_df.columns if f"{col}_rt" in merged_df.columns])

    # Handle overlap in time columns
    if lab_time_col == rt_time_col:
        rt_cols_to_check = [c for c in rt_cols_to_check if c != rt_time_col]

    merged_df = merged_df.dropna(subset=rt_cols_to_check, how='all')

    return merged_df, lab_time_col

def sequential_split(df, target_col):
    n = len(df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    return train_df, val_df, test_df

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def create_sequences(X, y, seq_length):
    xs = []
    ys = []
    for i in range(len(X) - seq_length + 1):
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length - 1])
    return np.array(xs), np.array(ys)

def train_lstm(X_train, y_train, X_val, y_val, seq_length, hidden_size, lr, epochs=100, patience=10):
    X_train_seq, y_train_seq = create_sequences(X_train, y_train, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val, y_val, seq_length)

    train_data = TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32), torch.tensor(y_train_seq, dtype=torch.float32))
    val_data = TensorDataset(torch.tensor(X_val_seq, dtype=torch.float32), torch.tensor(y_val_seq, dtype=torch.float32))

    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=32, shuffle=False)

    model = LSTMModel(input_size=X_train.shape[1], hidden_size=hidden_size)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float('inf')
    best_model_state = None
    patience_counter = 0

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
                loss = criterion(outputs.view(-1), batch_y.view(-1))
                val_loss += loss.item() * batch_X.size(0)
        val_loss /= len(val_loader.dataset)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            break

    model.load_state_dict(best_model_state)
    return model, best_val_loss

def feature_selection(train_df, target_col):
    numeric_df = train_df.select_dtypes(include=[np.number])
    correlations = numeric_df.corr()[target_col].abs()

    # Select features with correlation > 0.1, excluding target
    selected_features = correlations[correlations > 0.1].index.tolist()
    if target_col in selected_features:
        selected_features.remove(target_col)

    return selected_features

def main():
    args = parse_args()
    print(f"Loading lab data: {args.lab_data}")
    lab_df = pd.read_excel(args.lab_data)
    print(f"Loading real-time data: {args.rt_data}")
    rt_df = pd.read_excel(args.rt_data)

    print("Aligning data...")
    aligned_df, time_col = align_data(lab_df, rt_df)
    print(f"Aligned data shape: {aligned_df.shape}")

    # Assuming the first numeric column from lab data is the target, excluding time
    # This is a heuristic, adjust if specific target column name is needed
    numeric_cols = lab_df.select_dtypes(include=[np.number]).columns.tolist()
    if time_col in numeric_cols:
         numeric_cols.remove(time_col)
    target_col = numeric_cols[0]
    print(f"Target column detected as: {target_col}")

    # Forward fill then backward fill missing values
    aligned_df = aligned_df.ffill().bfill()

    print("Splitting data...")
    train_df, val_df, test_df = sequential_split(aligned_df, target_col)

    print("Selecting features...")
    selected_features = feature_selection(train_df, target_col)
    print(f"Selected {len(selected_features)} features.")

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    # Combine train and val for GridSearchCV with PredefinedSplit
    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))
    test_fold = np.concatenate([-1 * np.ones(len(X_train)), np.zeros(len(X_val))])
    ps = PredefinedSplit(test_fold)

    print("Training SVR...")
    svr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto', 0.1, 1],
        'svr__kernel': ['rbf', 'linear']
    }
    svr_grid = GridSearchCV(svr_pipeline, svr_param_grid, cv=ps, scoring='neg_root_mean_squared_error', n_jobs=-1)
    svr_grid.fit(X_train_val, y_train_val)
    svr_best = svr_grid.best_estimator_
    print(f"Best SVR params: {svr_grid.best_params_}")

    print("Training PLS...")
    pls_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    n_features = X_train.shape[1]
    n_samples = X_train.shape[0]
    max_components = min(n_features, n_samples, 20)
    pls_param_grid = {
        'pls__n_components': range(1, max_components + 1)
    }
    pls_grid = GridSearchCV(pls_pipeline, pls_param_grid, cv=ps, scoring='neg_root_mean_squared_error', n_jobs=-1)
    pls_grid.fit(X_train_val, y_train_val)
    pls_best = pls_grid.best_estimator_
    print(f"Best PLS params: {pls_grid.best_params_}")

    print("Training LSTM...")
    lstm_scaler = StandardScaler()
    X_train_scaled = lstm_scaler.fit_transform(X_train)
    X_val_scaled = lstm_scaler.transform(X_val)
    X_test_scaled = lstm_scaler.transform(X_test)

    lstm_param_grid = {
        'seq_length': [3, 5],
        'hidden_size': [16, 32],
        'lr': [0.01, 0.001]
    }

    best_lstm_model = None
    best_lstm_loss = float('inf')
    best_lstm_params = {}

    for seq_length in lstm_param_grid['seq_length']:
        for hidden_size in lstm_param_grid['hidden_size']:
            for lr in lstm_param_grid['lr']:
                # Ensure sequence length is valid for the data
                if len(X_train_scaled) < seq_length or len(X_val_scaled) < seq_length:
                    continue
                model, val_loss = train_lstm(X_train_scaled, y_train, X_val_scaled, y_val, seq_length, hidden_size, lr)
                if val_loss < best_lstm_loss:
                    best_lstm_loss = val_loss
                    best_lstm_model = model
                    best_lstm_params = {'seq_length': seq_length, 'hidden_size': hidden_size, 'lr': lr}

    print(f"Best LSTM params: {best_lstm_params}")

    print("Evaluating models on test set...")
    # SVR Predictions
    svr_preds = svr_best.predict(X_test)
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5

    # PLS Predictions
    pls_preds = pls_best.predict(X_test).flatten()
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    # LSTM Predictions
    seq_length = best_lstm_params['seq_length']
    if len(X_test_scaled) >= seq_length:
        X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test, seq_length)
        best_lstm_model.eval()
        with torch.no_grad():
            lstm_preds_seq = best_lstm_model(torch.tensor(X_test_seq, dtype=torch.float32)).numpy().flatten()

        # Pad LSTM predictions with NaNs to match test set length
        lstm_preds = np.full(len(y_test), np.nan)
        lstm_preds[seq_length - 1:] = lstm_preds_seq

        valid_lstm_idx = ~np.isnan(lstm_preds)
        lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        lstm_preds = np.full(len(y_test), np.nan)
        lstm_rmse = np.nan

    print(f"SVR RMSE: {svr_rmse:.4f}")
    print(f"PLS RMSE: {pls_rmse:.4f}")
    print(f"LSTM RMSE: {lstm_rmse:.4f}")

    print(f"Saving results to {args.output}...")
    results_df = test_df.copy()
    results_df['SVR_Prediction'] = svr_preds
    results_df['PLS_Prediction'] = pls_preds
    results_df['LSTM_Prediction'] = lstm_preds

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output) as writer:
        results_df.to_excel(writer, sheet_name='Test_Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print("Pipeline completed successfully.")

if __name__ == "__main__":
    main()
