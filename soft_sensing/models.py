import numpy as np
import pandas as pd
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV, ParameterGrid
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import copy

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
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length])
    return np.array(xs), np.array(ys)

def train_evaluate_svr(X_train, y_train, X_val, y_val, X_test, y_test):
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto', 0.1, 0.01],
        'svr__kernel': ['rbf', 'linear']
    }

    best_score = float('inf')
    best_model = None

    # Custom grid search over val set
    for params in ParameterGrid(param_grid):
        pipe.set_params(**params)
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_val)
        score = np.sqrt(mean_squared_error(y_val, preds))
        if score < best_score:
            best_score = score
            best_model = copy.deepcopy(pipe)

    # Retrain on train+val? Or just keep best model. Let's keep best model.
    # Predict on test
    test_preds = best_model.predict(X_test)
    test_rmse = np.sqrt(mean_squared_error(y_test, test_preds))
    return test_preds, test_rmse

def train_evaluate_pls(X_train, y_train, X_val, y_val, X_test, y_test):
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])

    max_comp = min(X_train.shape[1], 10)
    if max_comp < 1: max_comp = 1

    param_grid = {
        'pls__n_components': list(range(1, max_comp + 1))
    }

    best_score = float('inf')
    best_model = None

    for params in ParameterGrid(param_grid):
        pipe.set_params(**params)
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_val).flatten()
        score = np.sqrt(mean_squared_error(y_val, preds))
        if score < best_score:
            best_score = score
            best_model = copy.deepcopy(pipe)

    test_preds = best_model.predict(X_test).flatten()
    test_rmse = np.sqrt(mean_squared_error(y_test, test_preds))
    return test_preds, test_rmse

def train_evaluate_lstm(X_train, y_train, X_val, y_val, X_test, y_test):
    # Scale data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    param_grid = {
        'hidden_size': [16, 32, 64],
        'lr': [0.001, 0.01],
        'seq_length': [3, 5]
    }

    best_score = float('inf')
    best_model = None
    best_seq_len = None
    best_test_preds = None

    for params in ParameterGrid(param_grid):
        seq_length = params['seq_length']

        # Need enough data
        if len(X_train_scaled) <= seq_length or len(X_val_scaled) <= seq_length or len(X_test_scaled) <= seq_length:
            continue

        X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train, seq_length)
        X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val, seq_length)
        X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test, seq_length)

        train_dataset = TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32), torch.tensor(y_train_seq, dtype=torch.float32))
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

        model = LSTMModel(input_size=X_train.shape[1], hidden_size=params['hidden_size'])
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=params['lr'])

        # Train for some epochs
        epochs = 20
        model.train()
        for epoch in range(epochs):
            for batch_x, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_x)
                loss = criterion(outputs.view(-1), batch_y.view(-1))
                loss.backward()
                optimizer.step()

        # Evaluate on val
        model.eval()
        with torch.no_grad():
            val_outputs = model(torch.tensor(X_val_seq, dtype=torch.float32))
            val_loss = criterion(val_outputs.view(-1), torch.tensor(y_val_seq, dtype=torch.float32).view(-1))
            val_rmse = torch.sqrt(val_loss).item()

        if val_rmse < best_score:
            best_score = val_rmse
            best_model = copy.deepcopy(model)
            best_seq_len = seq_length

            # Predict on test
            with torch.no_grad():
                test_outputs = best_model(torch.tensor(X_test_seq, dtype=torch.float32))
                test_preds = test_outputs.view(-1).numpy()

                # Padding first seq_length elements with NaN or just aligning
                pad = np.full(seq_length, np.nan)
                best_test_preds = np.concatenate((pad, test_preds))


    if best_test_preds is None:
        return np.full(len(y_test), np.nan), float('inf')

    # Valid indices for RMSE
    valid_idx = ~np.isnan(best_test_preds)
    test_rmse = np.sqrt(mean_squared_error(y_test[valid_idx], best_test_preds[valid_idx]))

    return best_test_preds, test_rmse
