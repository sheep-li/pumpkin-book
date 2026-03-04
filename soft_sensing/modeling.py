import pandas as pd
import numpy as np
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import ParameterGrid
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# Function to perform absolute Pearson correlation feature selection
def select_features(df, target_col, threshold=0.1):
    """
    Select features based on absolute Pearson correlation with the target variable.
    Ignores non-numeric columns.
    """
    numeric_df = df.select_dtypes(include=[np.number])
    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column '{target_col}' must be numeric.")

    corr_matrix = numeric_df.corr()
    abs_corr_target = corr_matrix[target_col].abs()

    # Filter features based on threshold
    selected_features = abs_corr_target[abs_corr_target >= threshold].index.tolist()

    # Exclude the target column from the features
    if target_col in selected_features:
        selected_features.remove(target_col)

    print(f"Selected {len(selected_features)} features based on correlation threshold {threshold}.")
    return selected_features

# Function to split data sequentially
def split_data(X, y, train_ratio=0.7, val_ratio=0.15):
    """
    Sequential split into train, val, test without shuffling to maintain time-series structure.
    """
    n = len(X)
    train_idx = int(n * train_ratio)
    val_idx = int(n * (train_ratio + val_ratio))

    X_train, y_train = X.iloc[:train_idx], y.iloc[:train_idx]
    X_val, y_val = X.iloc[train_idx:val_idx], y.iloc[train_idx:val_idx]
    X_test, y_test = X.iloc[val_idx:], y.iloc[val_idx:]

    return X_train, y_train, X_val, y_val, X_test, y_test

# SVR Model optimization
def optimize_svr(X_train, y_train, X_val, y_val):
    param_grid = {
        'C': [0.1, 1, 10],
        'gamma': ['scale', 'auto', 0.1, 1],
        'kernel': ['rbf', 'linear']
    }

    best_rmse = float('inf')
    best_model = None
    best_params = None

    for params in ParameterGrid(param_grid):
        model = SVR(**params)
        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        rmse = root_mean_squared_error(y_val, preds)

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model
            best_params = params

    print(f"Best SVR Params: {best_params}, Val RMSE: {best_rmse:.4f}")
    return best_model

# PLS Model optimization
def optimize_pls(X_train, y_train, X_val, y_val):
    max_components = min(X_train.shape[1], 10)
    if max_components < 1:
        max_components = 1

    param_grid = {
        'n_components': range(1, max_components + 1)
    }

    best_rmse = float('inf')
    best_model = None
    best_params = None

    for params in ParameterGrid(param_grid):
        model = PLSRegression(**params)
        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        rmse = root_mean_squared_error(y_val, preds)

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model
            best_params = params

    print(f"Best PLS Params: {best_params}, Val RMSE: {best_rmse:.4f}")
    return best_model

# LSTM Model definition
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

# LSTM Model optimization
def optimize_lstm(X_train, y_train, X_val, y_val):
    param_grid = {
        'hidden_size': [16, 32],
        'learning_rate': [0.01, 0.001],
        'epochs': [50, 100]
    }

    # Prepare data for PyTorch (assuming sequence length of 1 for simplicity if data is just tabular time-aligned)
    # Convert to numpy arrays, add sequence dimension: (batch, seq_len, features)
    X_train_t = torch.tensor(X_train.values, dtype=torch.float32).unsqueeze(1)
    y_train_t = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1)
    X_val_t = torch.tensor(X_val.values, dtype=torch.float32).unsqueeze(1)
    y_val_t = torch.tensor(y_val.values, dtype=torch.float32).unsqueeze(1)

    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)

    input_size = X_train.shape[1]

    best_rmse = float('inf')
    best_model = None
    best_params = None

    for params in ParameterGrid(param_grid):
        model = LSTMModel(input_size, params['hidden_size'])
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=params['learning_rate'])

        for epoch in range(params['epochs']):
            model.train()
            for batch_x, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()

        # Evaluate
        model.eval()
        with torch.no_grad():
            val_preds = model(X_val_t)
            rmse = root_mean_squared_error(y_val, val_preds.numpy().ravel())

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model
            best_params = params

    print(f"Best LSTM Params: {best_params}, Val RMSE: {best_rmse:.4f}")
    return best_model

def evaluate_model(model, X_test, y_test, model_type="sklearn"):
    if model_type == "sklearn":
        preds = model.predict(X_test)
        if len(preds.shape) > 1 and preds.shape[1] == 1:
            preds = preds.ravel()
    elif model_type == "lstm":
        X_test_t = torch.tensor(X_test.values, dtype=torch.float32).unsqueeze(1)
        model.eval()
        with torch.no_grad():
            preds = model(X_test_t).numpy().ravel()

    rmse = root_mean_squared_error(y_test, preds)
    return preds, rmse
