import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import ParameterGrid
import copy

def train_svr(X_train, y_train, X_val, y_val):
    param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__epsilon': [0.01, 0.1, 0.2],
        'svr__kernel': ['rbf', 'linear']
    }

    best_score = float('inf')
    best_model = None

    for params in ParameterGrid(param_grid):
        model = Pipeline([
            ('scaler', StandardScaler()),
            ('svr', SVR(C=params['svr__C'], epsilon=params['svr__epsilon'], kernel=params['svr__kernel']))
        ])
        model.fit(X_train, y_train)

        preds = model.predict(X_val)
        score = root_mean_squared_error(y_val, preds)

        if score < best_score:
            best_score = score
            best_model = model

    return best_model

def train_pls(X_train, y_train, X_val, y_val):
    max_comp = min(X_train.shape[1], 10)
    if max_comp < 1:
        max_comp = 1

    param_grid = {
        'pls__n_components': range(1, max_comp + 1)
    }

    best_score = float('inf')
    best_model = None

    for params in ParameterGrid(param_grid):
        model = Pipeline([
            ('scaler', StandardScaler()),
            ('pls', PLSRegression(n_components=params['pls__n_components']))
        ])
        model.fit(X_train, y_train)

        preds = model.predict(X_val).flatten()
        score = root_mean_squared_error(y_val, preds)

        if score < best_score:
            best_score = score
            best_model = model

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
    for i in range(len(X) - seq_length):
        xs.append(X.iloc[i:(i + seq_length)].values)
        ys.append(y.iloc[i + seq_length])
    return np.array(xs), np.array(ys)

def train_lstm(X_train, y_train, X_val, y_val):
    param_grid = {
        'hidden_size': [16, 32],
        'lr': [0.001, 0.01],
        'seq_length': [3, 5]
    }

    best_score = float('inf')
    best_model_state = None
    best_params = None
    best_scaler = None

    # Needs sequence > 0
    if len(X_train) < max(param_grid['seq_length']) + 1:
        # Fallback to simple parameters if data is extremely small
        param_grid['seq_length'] = [1]

    for params in ParameterGrid(param_grid):
        seq_length = params['seq_length']
        hidden_size = params['hidden_size']
        lr = params['lr']

        if len(X_train) <= seq_length or len(X_val) <= seq_length:
            continue

        scaler = StandardScaler()
        X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
        X_val_scaled = pd.DataFrame(scaler.transform(X_val), columns=X_val.columns)

        X_seq_train, y_seq_train = create_sequences(X_train_scaled, y_train, seq_length)
        X_seq_val, y_seq_val = create_sequences(X_val_scaled, y_val, seq_length)

        if len(X_seq_train) == 0 or len(X_seq_val) == 0:
            continue

        X_tensor_train = torch.tensor(X_seq_train, dtype=torch.float32)
        y_tensor_train = torch.tensor(y_seq_train, dtype=torch.float32).view(-1, 1)
        X_tensor_val = torch.tensor(X_seq_val, dtype=torch.float32)
        y_tensor_val = torch.tensor(y_seq_val, dtype=torch.float32).view(-1, 1)

        model = LSTMModel(input_size=X_train.shape[1], hidden_size=hidden_size)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=lr)

        epochs = 50

        for epoch in range(epochs):
            model.train()
            optimizer.zero_grad()
            outputs = model(X_tensor_train)
            loss = criterion(outputs.view(-1), y_tensor_train.view(-1))
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_outputs = model(X_tensor_val)
            val_loss = root_mean_squared_error(y_seq_val, val_outputs.numpy().flatten())

            if val_loss < best_score:
                best_score = val_loss
                best_model_state = copy.deepcopy(model.state_dict())
                best_params = params
                best_scaler = scaler

    return best_model_state, best_params, best_scaler
