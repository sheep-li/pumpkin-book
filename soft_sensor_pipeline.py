import argparse
import sys
import pandas as pd
import numpy as np
from typing import Tuple, List
import copy

from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import PredefinedSplit, GridSearchCV
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

def parse_args():
    parser = argparse.ArgumentParser(description="Soft Sensor Pipeline for aligned lab and real-time data")
    parser.add_argument('lab_data', type=str, help='Path to laboratory data file (xlsx)')
    parser.add_argument('rt_data', type=str, help='Path to real-time data file (xlsx)')
    parser.add_argument('-o', '--output', type=str, default='output.xlsx', help='Path to output file (xlsx)')
    return parser.parse_args()

def detect_time_col(df: pd.DataFrame) -> str:
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        col_str = str(col).lower()
        if any(name in col_str for name in common_names):
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except Exception:
                pass
    raise ValueError("Could not automatically detect time column.")

def align_data(lab_df: pd.DataFrame, rt_df: pd.DataFrame) -> pd.DataFrame:
    lab_time_col = detect_time_col(lab_df)
    rt_time_col = detect_time_col(rt_df)

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(by=lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(by=rt_time_col)

    # Convert to standard datetime objects to ensure matching types
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # merge_asof requires sorting
    merged_df = pd.merge_asof(
        lab_df, rt_df,
        left_on=lab_time_col, right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # drop rows where no real-time data could be matched
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]
    rt_cols_in_merged = [c for c in rt_cols_in_merged if c in merged_df.columns]

    if rt_cols_in_merged:
        merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    # Drop the duplicate time column from rt_df if it exists under a different name or suffix
    if rt_time_col != lab_time_col and rt_time_col in merged_df.columns:
        merged_df = merged_df.drop(columns=[rt_time_col])
    if rt_time_col + '_rt' in merged_df.columns:
        merged_df = merged_df.drop(columns=[rt_time_col + '_rt'])

    return merged_df

def perform_feature_selection(train_df: pd.DataFrame, target_col: str, threshold: float = 0.1) -> List[str]:
    # Use only numeric columns
    numeric_df = train_df.select_dtypes(include=[np.number])
    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column '{target_col}' is not numeric or not found in training data.")

    correlations = numeric_df.corr()[target_col].abs()
    # Drop the target column from the selection
    correlations = correlations.drop(target_col)

    # Select features with correlation > threshold
    selected_features = correlations[correlations > threshold].index.tolist()
    return selected_features

def split_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # 70% train, 15% validation, 15% test
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    return train_df, val_df, test_df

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

def train_lstm(X_train, y_train, X_val, y_val, seq_length=3, epochs=100, batch_size=32, lr=0.01, hidden_size=32):
    # Standardize data
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train_scaled = scaler_X.fit_transform(X_train)
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
    X_val_scaled = scaler_X.transform(X_val)
    y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1)).flatten()

    X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train_scaled, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val_scaled, seq_length)

    if len(X_train_seq) == 0 or len(X_val_seq) == 0:
         # Not enough data for sequence
         return None, scaler_X, scaler_y, np.inf

    train_dataset = TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32), torch.tensor(y_train_seq, dtype=torch.float32))
    val_dataset = TensorDataset(torch.tensor(X_val_seq, dtype=torch.float32), torch.tensor(y_val_seq, dtype=torch.float32))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = LSTMModel(input_size=X_train.shape[1], hidden_size=hidden_size)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float('inf')
    best_model_state = None

    # Train
    for epoch in range(epochs):
        model.train()
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs.view(-1), batch_y.view(-1))
            loss.backward()
            optimizer.step()

        # Validate
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                outputs = model(batch_X)
                loss = criterion(outputs.view(-1), batch_y.view(-1))
                val_loss += loss.item()
        val_loss /= len(val_loader)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = copy.deepcopy(model.state_dict())

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    return model, scaler_X, scaler_y, best_val_loss

def predict_lstm(model, scaler_X, scaler_y, X_test, seq_length):
    if model is None:
        return np.full(len(X_test), np.nan)
    X_test_scaled = scaler_X.transform(X_test)
    X_test_seq, _ = create_sequences(X_test_scaled, np.zeros(len(X_test_scaled)), seq_length)
    if len(X_test_seq) == 0:
        return np.full(len(X_test), np.nan)

    model.eval()
    with torch.no_grad():
        preds_scaled = model(torch.tensor(X_test_seq, dtype=torch.float32)).numpy()

    preds = scaler_y.inverse_transform(preds_scaled).flatten()

    # Pad predictions to match original length (n - seq_length + 1)
    padded_preds = np.full(len(X_test), np.nan)
    padded_preds[seq_length - 1:] = preds
    return padded_preds

def optimize_sklearn_model(model_name, X_train, y_train, X_val, y_val):
    X_cv = np.vstack((X_train, X_val))
    y_cv = np.concatenate((y_train, y_val))

    # -1 for train, 0 for validation
    test_fold = np.concatenate([-1 * np.ones(len(X_train)), np.zeros(len(X_val))])
    ps = PredefinedSplit(test_fold)

    if len(X_val) == 0:
        # Fallback to standard CV if val set is empty
        cv = 3
    else:
        cv = ps

    if model_name == 'SVR':
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('svr', SVR())
        ])
        param_grid = {
            'svr__C': [0.1, 1, 10],
            'svr__epsilon': [0.01, 0.1, 0.2]
        }
    elif model_name == 'PLS':
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('pls', PLSRegression())
        ])
        max_comp = min(X_train.shape[1], X_train.shape[0], 10)
        param_grid = {
            'pls__n_components': range(1, max(2, max_comp + 1))
        }
    else:
         raise ValueError(f"Unknown model {model_name}")

    grid_search = GridSearchCV(pipeline, param_grid, cv=cv, scoring='neg_mean_squared_error', n_jobs=-1)
    grid_search.fit(X_cv, y_cv)

    return grid_search.best_estimator_

def main():
    args = parse_args()
    print(f"Running soft sensor pipeline with: lab={args.lab_data}, rt={args.rt_data}, out={args.output}")

    print("Loading data...")
    lab_df = pd.read_excel(args.lab_data)
    rt_df = pd.read_excel(args.rt_data)

    # Assume target is the first numeric column in lab data that is not the time column
    time_col_lab = detect_time_col(lab_df)
    target_cols = [col for col in lab_df.columns if col != time_col_lab and pd.api.types.is_numeric_dtype(lab_df[col])]
    if not target_cols:
        raise ValueError("No numeric target column found in lab data.")
    target_col = target_cols[0]
    print(f"Detected target column: {target_col}")

    print("Aligning data...")
    merged_df = align_data(lab_df, rt_df)

    # Fill NAs
    merged_df = merged_df.ffill().bfill()

    print("Splitting data...")
    train_df, val_df, test_df = split_data(merged_df)

    print("Performing feature selection on training data...")
    selected_features = perform_feature_selection(train_df, target_col)
    print(f"Selected {len(selected_features)} features based on Pearson correlation > 0.1")

    if len(selected_features) == 0:
        print("No features selected. Exiting.")
        sys.exit(0)

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    print("Optimizing SVR...")
    best_svr = optimize_sklearn_model('SVR', X_train, y_train, X_val, y_val)
    print(f"Best SVR params: {best_svr.named_steps['svr'].get_params()}")
    svr_preds = best_svr.predict(X_test).flatten()
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5

    print("Optimizing PLS...")
    best_pls = optimize_sklearn_model('PLS', X_train, y_train, X_val, y_val)
    print(f"Best PLS params: {best_pls.named_steps['pls'].get_params()}")
    pls_preds = best_pls.predict(X_test).flatten()
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    print("Optimizing LSTM...")
    # Basic grid search for LSTM parameters (seq_length, hidden_size)
    best_lstm_val_loss = float('inf')
    best_lstm_model = None
    best_scaler_X = None
    best_scaler_y = None
    best_seq_length = 3

    for seq_len in [3, 5]:
        for hidden in [16, 32]:
            model, sX, sY, val_loss = train_lstm(X_train, y_train, X_val, y_val, seq_length=seq_len, hidden_size=hidden)
            if val_loss < best_lstm_val_loss:
                best_lstm_val_loss = val_loss
                best_lstm_model = model
                best_scaler_X = sX
                best_scaler_y = sY
                best_seq_length = seq_len

    print(f"Best LSTM config: seq_length={best_seq_length}")
    lstm_preds = predict_lstm(best_lstm_model, best_scaler_X, best_scaler_y, X_test, best_seq_length)

    # Calculate RMSE ignoring NaNs
    valid_lstm_idx = ~np.isnan(lstm_preds)
    if np.any(valid_lstm_idx):
        lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        lstm_rmse = np.nan

    print(f"Test RMSE - SVR: {svr_rmse:.4f}, PLS: {pls_rmse:.4f}, LSTM: {lstm_rmse:.4f}")

    print(f"Saving results to {args.output}...")

    # Save Predictions
    time_col_merged = detect_time_col(merged_df)
    test_time = test_df[time_col_merged].values

    predictions_df = pd.DataFrame({
        'Timestamp': test_time,
        f'True_{target_col}': y_test,
        'SVR_Pred': svr_preds,
        'PLS_Pred': pls_preds,
        'LSTM_Pred': lstm_preds
    })

    # Save Metrics
    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output, engine='openpyxl') as writer:
        predictions_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print("Done!")

if __name__ == "__main__":
    main()
