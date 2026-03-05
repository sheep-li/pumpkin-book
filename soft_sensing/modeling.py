import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error

def feature_selection(df, target_col, threshold=0.1):
    """
    Selects features based on the absolute Pearson correlation with the target variable.
    Ignores non-numeric columns.
    """
    numeric_df = df.select_dtypes(include=[np.number])
    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column '{target_col}' not found or is not numeric.")

    correlations = numeric_df.corr()[target_col].abs()

    # Drop the target column from the feature list
    features = correlations.drop(target_col)

    # Select features above the threshold
    selected_features = features[features >= threshold].index.tolist()

    print(f"Selected {len(selected_features)} features with absolute correlation >= {threshold}")
    return selected_features

def sequential_train_val_test_split(df, selected_features, target_col, train_ratio=0.7, val_ratio=0.15):
    """
    Splits the data sequentially without shuffling to maintain time-series structure.
    Returns X_train, y_train, X_val, y_val, X_test, y_test
    """
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    X = df[selected_features]
    y = df[target_col]

    X_train = X.iloc[:train_end]
    y_train = y.iloc[:train_end]

    X_val = X.iloc[train_end:val_end]
    y_val = y.iloc[train_end:val_end]

    X_test = X.iloc[val_end:]
    y_test = y.iloc[val_end:]

    print(f"Data split: Train ({len(X_train)}), Val ({len(X_val)}), Test ({len(X_test)})")

    return X_train, y_train, X_val, y_val, X_test, y_test

from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
import math

def build_svr_model(X_train, y_train, X_val, y_val):
    print("Training SVR model with hyperparameter optimization...")
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # TimeSeriesSplit for CV to respect temporal ordering
    tscv = TimeSeriesSplit(n_splits=3)

    param_grid = {
        'C': [0.1, 1, 10, 100],
        'gamma': ['scale', 'auto', 0.1, 0.01],
        'kernel': ['rbf', 'linear']
    }

    svr = SVR()
    grid_search = GridSearchCV(svr, param_grid, cv=tscv, scoring='neg_mean_squared_error', n_jobs=-1)

    # Combine train and val for GridSearch, but we can just use train to fit the best model
    grid_search.fit(X_train_scaled, y_train)

    best_svr = grid_search.best_estimator_
    print(f"Best SVR parameters: {grid_search.best_params_}")

    # Evaluate on validation
    val_preds = best_svr.predict(X_val_scaled)
    val_rmse = math.sqrt(mean_squared_error(y_val, val_preds))
    print(f"SVR Validation RMSE: {val_rmse:.4f}")

    return best_svr, scaler

def build_pls_model(X_train, y_train, X_val, y_val):
    print("Training PLS model with hyperparameter optimization...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # Max components is the number of features or samples, whichever is smaller
    max_comp = min(X_train.shape[1], X_train.shape[0], 20)
    if max_comp < 1:
        max_comp = 1

    param_grid = {
        'n_components': range(1, max_comp + 1)
    }

    tscv = TimeSeriesSplit(n_splits=3)
    pls = PLSRegression()

    grid_search = GridSearchCV(pls, param_grid, cv=tscv, scoring='neg_mean_squared_error', n_jobs=-1)
    grid_search.fit(X_train_scaled, y_train)

    best_pls = grid_search.best_estimator_
    print(f"Best PLS parameters: {grid_search.best_params_}")

    # Evaluate on validation
    val_preds = best_pls.predict(X_val_scaled).flatten()
    val_rmse = math.sqrt(mean_squared_error(y_val, val_preds))
    print(f"PLS Validation RMSE: {val_rmse:.4f}")

    return best_pls, scaler

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x shape: (batch_size, sequence_length, input_size)
        out, _ = self.lstm(x)
        # Take the output of the last time step
        out = self.fc(out[:, -1, :])
        return out

def create_sequences(X, y, seq_length):
    xs = []
    ys = []
    for i in range(len(X) - seq_length):
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length])
    return np.array(xs), np.array(ys)

def build_lstm_model(X_train, y_train, X_val, y_val, seq_length=5):
    print("Training LSTM model with simple hyperparameter search...")
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    # We must reset index to align correctly
    X_train_np = X_train.values
    y_train_np = y_train.values.reshape(-1, 1)
    X_val_np = X_val.values
    y_val_np = y_val.values.reshape(-1, 1)

    X_train_scaled = scaler_X.fit_transform(X_train_np)
    y_train_scaled = scaler_y.fit_transform(y_train_np)
    X_val_scaled = scaler_X.transform(X_val_np)
    y_val_scaled = scaler_y.transform(y_val_np)

    X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train_scaled, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val_scaled, seq_length)

    if len(X_train_seq) == 0 or len(X_val_seq) == 0:
        print("Sequence length too long for the dataset size. Returning None.")
        return None, scaler_X, scaler_y, seq_length

    X_train_t = torch.tensor(X_train_seq, dtype=torch.float32)
    y_train_t = torch.tensor(y_train_seq, dtype=torch.float32)
    X_val_t = torch.tensor(X_val_seq, dtype=torch.float32)
    y_val_t = torch.tensor(y_val_seq, dtype=torch.float32)

    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False) # Important: not shuffled for TS

    input_size = X_train_t.shape[2]

    best_val_loss = float('inf')
    best_model = None
    best_params = {}

    # Simple grid search loop
    for hidden_size in [16, 32]:
        for lr in [0.01, 0.001]:
            model = LSTMModel(input_size, hidden_size)
            criterion = nn.MSELoss()
            optimizer = optim.Adam(model.parameters(), lr=lr)

            epochs = 50
            for epoch in range(epochs):
                model.train()
                for batch_X, batch_y in train_loader:
                    optimizer.zero_grad()
                    outputs = model(batch_X)
                    loss = criterion(outputs, batch_y)
                    loss.backward()
                    optimizer.step()

            model.eval()
            with torch.no_grad():
                val_preds = model(X_val_t)
                val_loss = criterion(val_preds, y_val_t).item()

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_model = model
                    best_params = {'hidden_size': hidden_size, 'lr': lr}

    print(f"Best LSTM parameters: {best_params}")

    # Calculate RMSE on validation in original scale
    best_model.eval()
    with torch.no_grad():
        val_preds_scaled = best_model(X_val_t).numpy()
        val_preds = scaler_y.inverse_transform(val_preds_scaled)
        y_val_orig = scaler_y.inverse_transform(y_val_t.numpy())
        val_rmse = math.sqrt(mean_squared_error(y_val_orig, val_preds))
        print(f"LSTM Validation RMSE: {val_rmse:.4f}")

    return best_model, scaler_X, scaler_y, seq_length
