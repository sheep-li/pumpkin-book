import numpy as np
import pandas as pd
import logging
from sklearn.model_selection import train_test_split, TimeSeriesSplit, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import root_mean_squared_error
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def split_data(df: pd.DataFrame, ts_col: str, feature_cols: list[str], target_col: str):
    """
    Split data chronologically into train, validation, and test sets.
    Ratios: 70% train, 15% validation, 15% test.
    Returns scaled X and y.
    """
    logging.info("Splitting data into train/val/test sets...")

    # Sort by timestamp to ensure chronological split
    df = df.sort_values(by=ts_col).reset_index(drop=True)

    n_samples = len(df)
    train_end = int(0.7 * n_samples)
    val_end = int(0.85 * n_samples)

    df_train = df.iloc[:train_end]
    df_val = df.iloc[train_end:val_end]
    df_test = df.iloc[val_end:]

    logging.info(f"Split sizes - Train: {len(df_train)}, Val: {len(df_val)}, Test: {len(df_test)}")

    X_train_raw = df_train[feature_cols].values
    y_train_raw = df_train[target_col].values
    X_val_raw = df_val[feature_cols].values
    y_val_raw = df_val[target_col].values
    X_test_raw = df_test[feature_cols].values
    y_test_raw = df_test[target_col].values

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train = scaler_X.fit_transform(X_train_raw)
    # y scaling needs 2D array
    y_train = scaler_y.fit_transform(y_train_raw.reshape(-1, 1)).ravel()

    X_val = scaler_X.transform(X_val_raw)
    y_val = scaler_y.transform(y_val_raw.reshape(-1, 1)).ravel()

    X_test = scaler_X.transform(X_test_raw)
    y_test = scaler_y.transform(y_test_raw.reshape(-1, 1)).ravel()

    # We also return timestamps and raw y for final evaluation output
    test_ts = df_test[ts_col].values

    return (X_train, y_train, X_val, y_val, X_test, y_test,
            scaler_X, scaler_y, test_ts, y_test_raw)


def optimize_and_train_svr(X_train, y_train, X_val, y_val):
    """
    Optimizes SVR hyperparameters.
    Since we have a fixed val set chronologically, we evaluate on val.
    """
    logging.info("Optimizing SVR...")
    # Simple grid search over C and gamma
    best_rmse = float('inf')
    best_model = None
    best_params = {}

    for C in [0.1, 1, 10]:
        for gamma in ['scale', 'auto', 0.1, 0.01]:
            model = SVR(C=C, gamma=gamma)
            model.fit(X_train, y_train)
            preds = model.predict(X_val)
            rmse = root_mean_squared_error(y_val, preds)
            if rmse < best_rmse:
                best_rmse = rmse
                best_model = model
                best_params = {'C': C, 'gamma': gamma}

    logging.info(f"Best SVR Params: {best_params}, Val RMSE: {best_rmse:.4f}")

    # Retrain on train + val
    X_train_full = np.vstack((X_train, X_val))
    y_train_full = np.concatenate((y_train, y_val))
    best_model.fit(X_train_full, y_train_full)

    return best_model


class LSTMPredictor(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1, dropout=0.0):
        super(LSTMPredictor, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x shape: (batch_size, sequence_length, input_size)
        out, _ = self.lstm(x)
        # Take the output of the last time step
        out = self.fc(out[:, -1, :])
        return out


def create_sequences(data_x, data_y, seq_length):
    xs = []
    ys = []
    for i in range(len(data_x) - seq_length + 1):
        xs.append(data_x[i:(i + seq_length)])
        ys.append(data_y[i + seq_length - 1])
    return np.array(xs), np.array(ys)


def optimize_and_train_lstm(X_train, y_train, X_val, y_val, max_epochs=50, seq_length=2):
    """
    Optimizes PyTorch LSTM model hyperparameters.
    seq_length should be small enough to allow some training sequences
    even for small validation/test sets.
    """
    logging.info("Optimizing LSTM...")

    # Create sequences for LSTM
    X_train_seq, y_train_seq = create_sequences(X_train, y_train, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val, y_val, seq_length)

    if len(X_val_seq) == 0:
        logging.warning("Validation set too small for the given sequence length. Falling back to simple model.")
        seq_length = 1
        X_train_seq, y_train_seq = create_sequences(X_train, y_train, seq_length)
        X_val_seq, y_val_seq = create_sequences(X_val, y_val, seq_length)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_tensor_x = torch.Tensor(X_train_seq).to(device)
    train_tensor_y = torch.Tensor(y_train_seq).view(-1, 1).to(device)
    val_tensor_x = torch.Tensor(X_val_seq).to(device)
    val_tensor_y = torch.Tensor(y_val_seq).view(-1, 1).to(device)

    train_dataset = TensorDataset(train_tensor_x, train_tensor_y)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)

    best_rmse = float('inf')
    best_params = {}
    best_model_state = None

    # In case data is extremely small
    if X_train_seq.ndim == 2:
         # Reshape to (batch, seq_len, features) if somehow 2D
         input_size = X_train_seq.shape[1]
    else:
         input_size = X_train_seq.shape[2]

    # Basic grid search
    for hidden_size in [16, 32]:
        for lr in [0.001, 0.01]:
            model = LSTMPredictor(input_size, hidden_size, num_layers=1).to(device)
            criterion = nn.MSELoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)

            # Training loop
            for epoch in range(max_epochs):
                model.train()
                for batch_x, batch_y in train_loader:
                    optimizer.zero_grad()
                    outputs = model(batch_x)
                    loss = criterion(outputs, batch_y)
                    loss.backward()
                    optimizer.step()

            # Validation
            model.eval()
            with torch.no_grad():
                val_outputs = model(val_tensor_x)
                val_loss = criterion(val_outputs, val_tensor_y)
                val_rmse = torch.sqrt(val_loss).item()

            if val_rmse < best_rmse:
                best_rmse = val_rmse
                best_params = {'hidden_size': hidden_size, 'lr': lr}
                best_model_state = model.state_dict()

    logging.info(f"Best LSTM Params: {best_params}, Val RMSE: {best_rmse:.4f}")

    # Restore best model and retrain on train+val
    best_model = LSTMPredictor(input_size, best_params['hidden_size'], num_layers=1).to(device)
    best_model.load_state_dict(best_model_state)

    X_train_full = np.vstack((X_train, X_val))
    y_train_full = np.concatenate((y_train, y_val))

    X_full_seq, y_full_seq = create_sequences(X_train_full, y_train_full, seq_length)

    full_tensor_x = torch.Tensor(X_full_seq).to(device)
    full_tensor_y = torch.Tensor(y_full_seq).view(-1, 1).to(device)
    full_dataset = TensorDataset(full_tensor_x, full_tensor_y)
    full_loader = DataLoader(full_dataset, batch_size=32, shuffle=False)

    optimizer = torch.optim.Adam(best_model.parameters(), lr=best_params['lr'])
    criterion = nn.MSELoss()

    logging.info("Retraining best LSTM on full train+val set...")
    for epoch in range(max_epochs):
        best_model.train()
        for batch_x, batch_y in full_loader:
            optimizer.zero_grad()
            outputs = best_model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

    return best_model, seq_length

def optimize_and_train_pls(X_train, y_train, X_val, y_val):
    """
    Optimizes PLS hyperparameters (n_components).
    """
    logging.info("Optimizing PLS...")
    best_rmse = float('inf')
    best_model = None
    best_params = {}

    max_components = min(10, X_train.shape[1])

    for n_comp in range(1, max_components + 1):
        model = PLSRegression(n_components=n_comp)
        model.fit(X_train, y_train)
        preds = model.predict(X_val).ravel()
        rmse = root_mean_squared_error(y_val, preds)
        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model
            best_params = {'n_components': n_comp}

    logging.info(f"Best PLS Params: {best_params}, Val RMSE: {best_rmse:.4f}")

    # Retrain on train + val
    X_train_full = np.vstack((X_train, X_val))
    y_train_full = np.concatenate((y_train, y_val))
    best_model.fit(X_train_full, y_train_full)

    return best_model
