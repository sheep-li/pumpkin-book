import pandas as pd
import numpy as np
import argparse
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import PredefinedSplit, GridSearchCV
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import copy

def get_time_column(df):
    """Automatically detect the time column by checking for common names or parsing."""
    common_names = ['time', 'date', 'timestamp']
    for col in df.columns:
        if col.lower() in common_names:
            return col

    # Try parsing first 10 rows
    for col in df.columns:
        if df[col].dtype.kind not in 'iufc':
            try:
                pd.to_datetime(df[col].head(10))
                return col
            except Exception:
                pass
    raise ValueError("Could not detect time column")

def align_data(lab_file, rt_file):
    """Loads and aligns lab and rt data."""
    lab_df = pd.read_excel(lab_file)
    rt_df = pd.read_excel(rt_file)

    lab_time_col = get_time_column(lab_df)
    rt_time_col = get_time_column(rt_df)

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Ensure they are sorted
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Align data (laboratory data is base)
    aligned_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='backward')

    # Drop resulting NaNs
    aligned_df = aligned_df.dropna().reset_index(drop=True)
    return aligned_df

def split_data(df, train_ratio=0.7, valid_ratio=0.15, test_ratio=0.15):
    """Sequentially split the data."""
    n = len(df)
    train_end = int(n * train_ratio)
    valid_end = int(n * (train_ratio + valid_ratio))

    train_df = df.iloc[:train_end]
    valid_df = df.iloc[train_end:valid_end]
    test_df = df.iloc[valid_end:]

    return train_df, valid_df, test_df

def select_features(train_df, target_col):
    """Perform Pearson correlation-based feature selection on training data."""
    numeric_df = train_df.select_dtypes(include=[np.number])
    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column '{target_col}' is not numeric or not in the dataframe.")

    correlations = numeric_df.corrwith(numeric_df[target_col])
    # Exclude target column from features
    features = correlations.drop(target_col)

    # Select features with absolute correlation > 0.1
    selected_features = features[features.abs() > 0.1].index.tolist()

    return selected_features

def train_svr(X_train, y_train, X_valid, y_valid):
    """Trains SVR with hyperparameter optimization using GridSearchCV."""
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])

    param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto', 0.1, 0.01],
        'svr__kernel': ['rbf', 'linear']
    }

    # Combine train and valid for PredefinedSplit
    X_combined = pd.concat([X_train, X_valid], axis=0)
    y_combined = pd.concat([y_train, y_valid], axis=0)

    # Create split: -1 for train, 0 for valid
    test_fold = np.concatenate([np.full(len(X_train), -1), np.zeros(len(X_valid))])
    ps = PredefinedSplit(test_fold)

    grid = GridSearchCV(pipeline, param_grid, cv=ps, scoring='neg_root_mean_squared_error', n_jobs=-1)
    grid.fit(X_combined, y_combined)

    return grid.best_estimator_

def train_pls(X_train, y_train, X_valid, y_valid):
    """Trains PLS with hyperparameter optimization using GridSearchCV."""
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])

    # n_components cannot exceed the number of features
    max_comp = min(10, X_train.shape[1])
    param_grid = {
        'pls__n_components': range(1, max_comp + 1)
    }

    # Combine train and valid for PredefinedSplit
    X_combined = pd.concat([X_train, X_valid], axis=0)
    y_combined = pd.concat([y_train, y_valid], axis=0)

    # Create split: -1 for train, 0 for valid
    test_fold = np.concatenate([np.full(len(X_train), -1), np.zeros(len(X_valid))])
    ps = PredefinedSplit(test_fold)

    grid = GridSearchCV(pipeline, param_grid, cv=ps, scoring='neg_root_mean_squared_error', n_jobs=-1)
    grid.fit(X_combined, y_combined)

    return grid.best_estimator_

# --- PyTorch LSTM Implementation ---

def create_sequences(X, y, seq_length):
    xs = []
    ys = []
    for i in range(len(X) - seq_length):
        xs.append(X.iloc[i:(i + seq_length)].values)
        ys.append(y.iloc[i + seq_length])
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

def train_lstm_model(X_train, y_train, X_valid, y_valid, input_size, seq_length, hidden_size, lr, epochs=100, patience=10):
    X_train_seq, y_train_seq = create_sequences(X_train, y_train, seq_length)
    X_valid_seq, y_valid_seq = create_sequences(X_valid, y_valid, seq_length)

    if len(X_train_seq) == 0 or len(X_valid_seq) == 0:
        return None, float('inf') # Sequence length too long

    train_dataset = TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32), torch.tensor(y_train_seq, dtype=torch.float32))
    valid_dataset = TensorDataset(torch.tensor(X_valid_seq, dtype=torch.float32), torch.tensor(y_valid_seq, dtype=torch.float32))

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=32, shuffle=False)

    model = LSTMModel(input_size, hidden_size)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_loss = float('inf')
    best_model_wts = copy.deepcopy(model.state_dict())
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
        valid_loss = 0.0
        with torch.no_grad():
            for batch_X, batch_y in valid_loader:
                outputs = model(batch_X)
                loss = criterion(outputs.view(-1), batch_y.view(-1))
                valid_loss += loss.item() * batch_X.size(0)
        valid_loss /= len(valid_loader.dataset)

        if valid_loss < best_loss:
            best_loss = valid_loss
            best_model_wts = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            break

    model.load_state_dict(best_model_wts)
    return model, best_loss

def optimize_lstm(X_train, y_train, X_valid, y_valid):
    """Grid search for LSTM hyperparameters."""
    # Scale data before sequences
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_valid_scaled = pd.DataFrame(scaler.transform(X_valid), columns=X_valid.columns)

    param_grid = {
        'seq_length': [3, 5],
        'hidden_size': [16, 32],
        'lr': [0.01, 0.001]
    }

    best_model = None
    best_loss = float('inf')
    best_params = {}

    input_size = X_train.shape[1]

    for seq_length in param_grid['seq_length']:
        for hidden_size in param_grid['hidden_size']:
            for lr in param_grid['lr']:
                model, valid_loss = train_lstm_model(
                    X_train_scaled, y_train, X_valid_scaled, y_valid,
                    input_size, seq_length, hidden_size, lr
                )
                if valid_loss < best_loss:
                    best_loss = valid_loss
                    best_model = model
                    best_params = {'seq_length': seq_length, 'hidden_size': hidden_size, 'lr': lr}

    return best_model, best_params, scaler

def main():
    parser = argparse.ArgumentParser(description="Align data and train models (SVR, PLS, LSTM).")
    parser.add_argument("lab_file", help="Path to laboratory data xlsx file")
    parser.add_argument("rt_file", help="Path to real-time data xlsx file")
    parser.add_argument("-o", "--output", default="results.xlsx", help="Output xlsx file for test results")
    args = parser.parse_args()

    # 1. Align Data
    aligned_df = align_data(args.lab_file, args.rt_file)
    print(f"Data aligned. Total samples: {len(aligned_df)}")

    # Target is assumed to be the first numeric column from the lab file that isn't the time column
    lab_df = pd.read_excel(args.lab_file)
    lab_time_col = get_time_column(lab_df)
    target_cols = [c for c in lab_df.columns if c != lab_time_col and pd.api.types.is_numeric_dtype(lab_df[c])]
    if not target_cols:
        raise ValueError("Could not find a numeric target column in laboratory data.")
    target_col = target_cols[0]
    print(f"Target column detected: {target_col}")

    # 2. Split Data
    train_df, valid_df, test_df = split_data(aligned_df)

    # 3. Feature Selection (on training set only)
    selected_features = select_features(train_df, target_col)
    print(f"Selected {len(selected_features)} features based on Pearson correlation.")

    X_train = train_df[selected_features]
    y_train = train_df[target_col]
    X_valid = valid_df[selected_features]
    y_valid = valid_df[target_col]
    X_test = test_df[selected_features]
    y_test = test_df[target_col]

    # 4. Train Models
    print("Training SVR...")
    svr_model = train_svr(X_train, y_train, X_valid, y_valid)

    print("Training PLS...")
    pls_model = train_pls(X_train, y_train, X_valid, y_valid)

    print("Training LSTM...")
    lstm_model, lstm_params, lstm_scaler = optimize_lstm(X_train, y_train, X_valid, y_valid)

    # 5. Evaluate on Test Set
    svr_preds = svr_model.predict(X_test)
    pls_preds = pls_model.predict(X_test).flatten()

    svr_rmse = root_mean_squared_error(y_test, svr_preds)
    pls_rmse = root_mean_squared_error(y_test, pls_preds)

    # LSTM testing
    X_test_scaled = pd.DataFrame(lstm_scaler.transform(X_test), columns=X_test.columns)
    X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test, lstm_params['seq_length'])

    lstm_preds_seq = []
    if lstm_model is not None and len(X_test_seq) > 0:
        lstm_model.eval()
        with torch.no_grad():
            outputs = lstm_model(torch.tensor(X_test_seq, dtype=torch.float32))
            lstm_preds_seq = outputs.view(-1).numpy()

    # Pad LSTM predictions to match original test set length (due to sliding window)
    pad_len = len(X_test) - len(lstm_preds_seq)
    lstm_preds_full = np.pad(lstm_preds_seq, (pad_len, 0), constant_values=np.nan)

    # Calculate LSTM RMSE ignoring NaNs
    valid_lstm_idx = ~np.isnan(lstm_preds_full)
    if np.any(valid_lstm_idx):
        lstm_rmse = root_mean_squared_error(y_test.values[valid_lstm_idx], lstm_preds_full[valid_lstm_idx])
    else:
        lstm_rmse = np.nan

    print(f"Test RMSE - SVR: {svr_rmse:.4f}, PLS: {pls_rmse:.4f}, LSTM: {lstm_rmse:.4f}")

    # 6. Save results
    results_df = pd.DataFrame({
        'True_Values': y_test.values,
        'SVR_Predictions': svr_preds,
        'PLS_Predictions': pls_preds,
        'LSTM_Predictions': lstm_preds_full
    })

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output) as writer:
        results_df.to_excel(writer, sheet_name='Test_Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Results saved to {args.output}")

if __name__ == "__main__":
    main()
