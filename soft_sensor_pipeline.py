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

    for col in df.columns:
        if df[col].dtype != 'object':
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except Exception:
            continue
    return None

def align_data(lab_df, rt_df):
    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    if not lab_time_col or not rt_time_col:
        raise ValueError("Could not find time columns in data.")

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(rt_time_col)

    # Use merge_asof backward
    aligned_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    return aligned_df, lab_time_col

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def create_sequences(X, y, seq_length=5):
    Xs, ys = [], []
    for i in range(len(X) - seq_length + 1):
        Xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length - 1])
    return np.array(Xs), np.array(ys)

def train_evaluate_lstm(X_train, y_train, X_val, y_val, X_test, y_test, seq_length=5, epochs=100, batch_size=32, patience=10):
    if len(X_train) < seq_length or len(X_val) < seq_length or len(X_test) < seq_length:
        print("Data too short for LSTM sequences. Padding predictions.")
        return np.full(len(y_test), np.nan)

    X_train_seq, y_train_seq = create_sequences(X_train, y_train, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val, y_val, seq_length)
    X_test_seq, y_test_seq = create_sequences(X_test, y_test, seq_length)

    train_data = TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32), torch.tensor(y_train_seq, dtype=torch.float32))
    val_data = TensorDataset(torch.tensor(X_val_seq, dtype=torch.float32), torch.tensor(y_val_seq, dtype=torch.float32))

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)

    model = LSTMModel(input_size=X_train_seq.shape[2])
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    best_val_loss = float('inf')
    best_model_wts = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0

    for epoch in range(epochs):
        model.train()
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs.view(-1), y_batch.view(-1))
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                outputs = model(X_batch)
                loss = criterion(outputs.view(-1), y_batch.view(-1))
                val_loss += loss.item() * X_batch.size(0)
        val_loss /= len(val_loader.dataset)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_wts = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    model.load_state_dict(best_model_wts)
    model.eval()

    with torch.no_grad():
        X_test_tensor = torch.tensor(X_test_seq, dtype=torch.float32)
        test_preds = model(X_test_tensor).numpy().flatten()

    # Pad predictions to match original length
    padded_preds = np.full(len(y_test), np.nan)
    padded_preds[seq_length - 1:] = test_preds

    return padded_preds

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('lab_data_file', help="Path to laboratory data file (.xlsx)")
    parser.add_argument('rt_data_file', help="Path to real-time data file (.xlsx)")
    parser.add_argument('-o', '--output', required=True, help="Path to output file (.xlsx)")
    args = parser.parse_args()

    lab_df = pd.read_excel(args.lab_data_file)
    rt_df = pd.read_excel(args.rt_data_file)

    aligned_df, time_col = align_data(lab_df, rt_df)

    # Find target variable: first numeric col in lab_df that isn't the time col
    target_col = None
    lab_numeric_cols = lab_df.select_dtypes(include=[np.number]).columns
    for col in lab_numeric_cols:
        if col != time_col:
            target_col = col
            break

    if target_col is None:
        raise ValueError("Could not find a numeric target column in laboratory data.")

    print(f"Target column: {target_col}")

    # Drop target col NaNs and ffill/bfill others
    aligned_df = aligned_df.dropna(subset=[target_col])
    aligned_df = aligned_df.ffill().bfill()

    # Exclude time column and target column from features
    feature_cols = [c for c in aligned_df.columns if c not in [time_col, target_col] and pd.api.types.is_numeric_dtype(aligned_df[c])]

    if not feature_cols:
        raise ValueError("No numeric features found after alignment.")

    # Feature selection: Pearson correlation
    corr_matrix = aligned_df[feature_cols + [target_col]].corr()
    corr_with_target = corr_matrix[target_col].abs().drop(target_col)
    # Select features with correlation > 0.1
    selected_features = corr_with_target[corr_with_target > 0.1].index.tolist()

    if not selected_features:
        print("No features with correlation > 0.1. Using all numeric features.")
        selected_features = feature_cols

    X = aligned_df[selected_features].values
    y = aligned_df[target_col].values
    timestamps = aligned_df[time_col].values

    # Sequential split: 70% Train, 15% Val, 15% Test
    n = len(aligned_df)
    train_end = int(0.7 * n)
    val_end = int(0.85 * n)

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]
    timestamps_test = timestamps[val_end:]

    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError("Dataset is too small to split.")

    # Combine Train + Val for GridSearchCV predefined split
    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))
    test_fold = np.concatenate([-1 * np.ones(len(X_train)), np.zeros(len(X_val))])
    ps = PredefinedSplit(test_fold)

    # Scikit-learn models pipeline
    scaler = StandardScaler()
    X_train_val_scaled = scaler.fit_transform(X_train_val)
    X_test_scaled = scaler.transform(X_test)

    print("Training SVR...")
    svr_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_params = {'svr__C': [0.1, 1, 10], 'svr__gamma': ['scale', 'auto']}
    # Use fallback 2-fold CV if predefined split fails
    cv_strategy = ps if len(X_val) > 0 else 2
    svr_grid = GridSearchCV(svr_pipe, svr_params, cv=cv_strategy, scoring='neg_mean_squared_error')
    svr_grid.fit(X_train_val, y_train_val)
    svr_preds = svr_grid.predict(X_test)

    print("Training PLS...")
    max_components = min(X_train_val.shape[1], X_train_val.shape[0])
    pls_components = list(range(1, max(2, min(5, max_components + 1))))

    pls_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    pls_params = {'pls__n_components': pls_components}
    pls_grid = GridSearchCV(pls_pipe, pls_params, cv=cv_strategy, scoring='neg_mean_squared_error')
    pls_grid.fit(X_train_val, y_train_val)
    pls_preds = pls_grid.predict(X_test).flatten()

    print("Training PyTorch LSTM...")
    # Scale for LSTM
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    # Using X_test_scaled from before

    lstm_preds = train_evaluate_lstm(X_train_scaled, y_train, X_val_scaled, y_val, X_test_scaled, y_test)

    # Calculate RMSE
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    valid_lstm_idx = ~np.isnan(lstm_preds)
    if valid_lstm_idx.sum() > 0:
        lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        lstm_rmse = np.nan

    print(f"Test RMSE - SVR: {svr_rmse:.4f}, PLS: {pls_rmse:.4f}, LSTM: {lstm_rmse:.4f}")

    # Prepare outputs
    preds_df = pd.DataFrame({
        'Timestamp': timestamps_test,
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
        preds_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Results saved to {args.output}")

if __name__ == '__main__':
    main()
