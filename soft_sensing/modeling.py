import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error
import itertools
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

def select_features(df, target_col, threshold=0.1):
    """
    Selects features based on absolute Pearson correlation with the target.
    Ignores non-numeric columns and the target column itself.
    """
    # Select numeric columns only
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    if target_col not in numeric_cols:
        raise ValueError(f"Target column '{target_col}' must be numeric.")

    correlations = df[numeric_cols].corr()[target_col].abs()

    # Drop the target column from correlations
    correlations = correlations.drop(index=target_col)

    # Filter by threshold
    selected_features = correlations[correlations >= threshold].index.tolist()

    print(f"Selected {len(selected_features)} features with |correlation| >= {threshold}.")
    return selected_features

def split_data(df, target_col, selected_features, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    Splits data sequentially into train, validation, and test sets.
    """
    # Filter df by selected features and target
    data = df[selected_features + [target_col]].dropna()

    X = data[selected_features].values
    y = data[target_col].values

    n = len(data)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    print(f"Data split: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
    return X_train, y_train, X_val, y_val, X_test, y_test

def evaluate_pls(X_train, y_train, X_val, y_val, X_test, y_test):
    """
    Train and evaluate PLS model with hyperparameter optimization using validation set.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    best_rmse = float('inf')
    best_n_components = 1

    max_components = min(10, X_train.shape[1])
    for n_components in range(1, max_components + 1):
        pls = PLSRegression(n_components=n_components)
        pls.fit(X_train_scaled, y_train)
        preds = pls.predict(X_val_scaled)
        rmse = np.sqrt(mean_squared_error(y_val, preds))
        if rmse < best_rmse:
            best_rmse = rmse
            best_n_components = n_components

    print(f"Best PLS components: {best_n_components} (Val RMSE: {best_rmse:.4f})")

    # Train on train+val and evaluate on test
    X_train_full = np.vstack((X_train_scaled, X_val_scaled))
    y_train_full = np.concatenate((y_train, y_val))

    best_pls = PLSRegression(n_components=best_n_components)
    best_pls.fit(X_train_full, y_train_full)

    test_preds = best_pls.predict(X_test_scaled).flatten()
    test_rmse = np.sqrt(mean_squared_error(y_test, test_preds))
    print(f"PLS Test RMSE: {test_rmse:.4f}")

    return test_preds, test_rmse

class SimpleLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(SimpleLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def evaluate_lstm(X_train, y_train, X_val, y_val, X_test, y_test, seq_length=5):
    """
    Train and evaluate LSTM model with simple hyperparameter optimization.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    def create_sequences(X, y, seq_length):
        xs, ys = [], []
        if len(X) <= seq_length:
            return np.array(xs), np.array(ys)
        for i in range(len(X) - seq_length):
            xs.append(X[i:(i + seq_length)])
            ys.append(y[i + seq_length])
        return np.array(xs), np.array(ys)

    X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val, seq_length)
    X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test, seq_length)

    # Handle cases where data is too small to form sequences
    if len(X_train_seq) == 0 or len(X_test_seq) == 0:
        print("Dataset too small for LSTM sequence generation. Returning zeros.")
        return np.zeros(len(y_test)), float('inf')

    train_data = TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32), torch.tensor(y_train_seq, dtype=torch.float32).unsqueeze(1))
    val_data = TensorDataset(torch.tensor(X_val_seq, dtype=torch.float32), torch.tensor(y_val_seq, dtype=torch.float32).unsqueeze(1))
    test_data = TensorDataset(torch.tensor(X_test_seq, dtype=torch.float32), torch.tensor(y_test_seq, dtype=torch.float32).unsqueeze(1))

    hidden_sizes = [16, 32]
    lrs = [0.01, 0.001]
    best_rmse = float('inf')
    best_params = {}

    for hidden_size, lr in itertools.product(hidden_sizes, lrs):
        model = SimpleLSTM(input_size=X_train_seq.shape[2], hidden_size=hidden_size)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=lr)
        train_loader = DataLoader(train_data, batch_size=32, shuffle=True)

        epochs = 20
        model.train()
        for epoch in range(epochs):
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()

        model.eval()
        with torch.no_grad():
            val_preds = model(torch.tensor(X_val_seq, dtype=torch.float32))
            val_rmse = np.sqrt(mean_squared_error(y_val_seq, val_preds.numpy()))

        if val_rmse < best_rmse:
            best_rmse = val_rmse
            best_params = {'hidden_size': hidden_size, 'lr': lr}

    print(f"Best LSTM params: {best_params} (Val RMSE: {best_rmse:.4f})")

    # Train best model on train+val
    X_train_full_seq = np.vstack((X_train_seq, X_val_seq))
    y_train_full_seq = np.concatenate((y_train_seq, y_val_seq))
    full_train_data = TensorDataset(torch.tensor(X_train_full_seq, dtype=torch.float32), torch.tensor(y_train_full_seq, dtype=torch.float32).unsqueeze(1))
    full_train_loader = DataLoader(full_train_data, batch_size=32, shuffle=True)

    best_model = SimpleLSTM(input_size=X_train_full_seq.shape[2], hidden_size=best_params['hidden_size'])
    optimizer = optim.Adam(best_model.parameters(), lr=best_params['lr'])
    best_model.train()
    for epoch in range(30):
        for batch_X, batch_y in full_train_loader:
            optimizer.zero_grad()
            outputs = best_model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

    best_model.eval()
    with torch.no_grad():
        test_preds = best_model(torch.tensor(X_test_seq, dtype=torch.float32)).numpy().flatten()
        test_rmse = np.sqrt(mean_squared_error(y_test_seq, test_preds))

    print(f"LSTM Test RMSE: {test_rmse:.4f}")

    # Align predictions length with original y_test (pad beginning with nan or first prediction)
    padded_preds = np.empty(len(y_test))
    padded_preds[:] = np.nan
    padded_preds[seq_length:] = test_preds

    return padded_preds, test_rmse

def evaluate_svr(X_train, y_train, X_val, y_val, X_test, y_test):
    """
    Train and evaluate SVR model with hyperparameter optimization using validation set.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    C_values = [0.1, 1, 10, 100]
    gamma_values = ['scale', 'auto', 0.1, 0.01]

    best_rmse = float('inf')
    best_params = {}

    for C, gamma in itertools.product(C_values, gamma_values):
        svr = SVR(C=C, gamma=gamma)
        svr.fit(X_train_scaled, y_train)
        preds = svr.predict(X_val_scaled)
        rmse = np.sqrt(mean_squared_error(y_val, preds))
        if rmse < best_rmse:
            best_rmse = rmse
            best_params = {'C': C, 'gamma': gamma}

    print(f"Best SVR params: {best_params} (Val RMSE: {best_rmse:.4f})")

    # Train on train+val and evaluate on test
    X_train_full = np.vstack((X_train_scaled, X_val_scaled))
    y_train_full = np.concatenate((y_train, y_val))

    best_svr = SVR(**best_params)
    best_svr.fit(X_train_full, y_train_full)

    test_preds = best_svr.predict(X_test_scaled)
    test_rmse = np.sqrt(mean_squared_error(y_test, test_preds))
    print(f"SVR Test RMSE: {test_rmse:.4f}")

    return test_preds, test_rmse
