import pandas as pd
import numpy as np
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import ParameterGrid
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import copy

def optimize_svr(X_train, y_train, X_val, y_val):
    param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto', 0.1, 1],
        'svr__kernel': ['rbf']
    }

    best_rmse = float('inf')
    best_model = None

    for params in ParameterGrid(param_grid):
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('svr', SVR())
        ])

        pipeline.set_params(**params)
        pipeline.fit(X_train, y_train)

        preds = pipeline.predict(X_val)
        rmse = root_mean_squared_error(y_val, preds)

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = pipeline

    return best_model

def optimize_pls(X_train, y_train, X_val, y_val):
    max_components = min(X_train.shape[1], 10)
    param_grid = {
        'pls__n_components': range(1, max_components + 1)
    }

    best_rmse = float('inf')
    best_model = None

    for params in ParameterGrid(param_grid):
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('pls', PLSRegression())
        ])

        pipeline.set_params(**params)
        pipeline.fit(X_train, y_train)

        preds = pipeline.predict(X_val)
        rmse = root_mean_squared_error(y_val, preds)

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = pipeline

    return best_model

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
        xs.append(X[i:i+seq_length])
        if y is not None:
            ys.append(y[i+seq_length-1])
    return np.array(xs), np.array(ys) if y is not None else None

def optimize_lstm(X_train, y_train, X_val, y_val):
    param_grid = {
        'hidden_size': [16, 32],
        'lr': [0.01, 0.001],
        'seq_length': [3, 5]
    }

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train_scaled = scaler_X.fit_transform(X_train)
    y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).flatten()
    X_val_scaled = scaler_X.transform(X_val)
    y_val_scaled = scaler_y.transform(y_val.values.reshape(-1, 1)).flatten()

    best_rmse = float('inf')
    best_model_info = None

    epochs = 100
    patience = 10

    for params in ParameterGrid(param_grid):
        seq_length = params['seq_length']

        # Need to prepend previous data to val set so predictions align properly
        # We append the last (seq_length - 1) rows of train to val
        if len(X_train_scaled) >= seq_length - 1:
            X_val_extended = np.vstack((X_train_scaled[-(seq_length-1):], X_val_scaled))
            y_val_extended = np.concatenate((y_train_scaled[-(seq_length-1):], y_val_scaled))
        else:
            continue

        X_seq_train, y_seq_train = create_sequences(X_train_scaled, y_train_scaled, seq_length)
        X_seq_val, y_seq_val = create_sequences(X_val_extended, y_val_extended, seq_length)

        train_dataset = TensorDataset(torch.tensor(X_seq_train, dtype=torch.float32),
                                      torch.tensor(y_seq_train, dtype=torch.float32).unsqueeze(-1))
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

        val_dataset = TensorDataset(torch.tensor(X_seq_val, dtype=torch.float32),
                                    torch.tensor(y_seq_val, dtype=torch.float32).unsqueeze(-1))
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

        model = LSTMModel(input_size=X_train.shape[1], hidden_size=params['hidden_size'])
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=params['lr'])

        best_val_loss = float('inf')
        best_model_state = None
        patience_counter = 0

        for epoch in range(epochs):
            model.train()
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()

            model.eval()
            val_loss = 0
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    outputs = model(batch_X)
                    loss = criterion(outputs, batch_y)
                    val_loss += loss.item() * batch_X.size(0)
            val_loss /= len(val_dataset)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    break

        # Load best model for this config
        model.load_state_dict(best_model_state)
        model.eval()

        # Calculate validation RMSE
        with torch.no_grad():
            preds_scaled = model(torch.tensor(X_seq_val, dtype=torch.float32)).numpy().flatten()
            preds = scaler_y.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()
            rmse = root_mean_squared_error(y_val, preds)

        if rmse < best_rmse:
            best_rmse = rmse
            best_model_info = {
                'model': copy.deepcopy(model),
                'scaler_X': copy.deepcopy(scaler_X),
                'scaler_y': copy.deepcopy(scaler_y),
                'seq_length': seq_length,
                'params': params
            }

    return best_model_info

def predict_lstm(model_info, X_train, X_val, X_test):
    model = model_info['model']
    scaler_X = model_info['scaler_X']
    scaler_y = model_info['scaler_y']
    seq_length = model_info['seq_length']

    # Scale test set
    X_test_scaled = scaler_X.transform(X_test)

    # To get predictions for the first seq_length-1 items in test set, we need the end of val set
    X_val_scaled = scaler_X.transform(X_val)

    X_test_extended = np.vstack((X_val_scaled[-(seq_length-1):], X_test_scaled))
    X_seq_test, _ = create_sequences(X_test_extended, None, seq_length)

    model.eval()
    with torch.no_grad():
        preds_scaled = model(torch.tensor(X_seq_test, dtype=torch.float32)).numpy().flatten()
        preds = scaler_y.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()

    return preds
