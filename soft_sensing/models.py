import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import root_mean_squared_error
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, PredefinedSplit
import copy

def get_rmse(y_true, y_pred):
    """Calculate RMSE"""
    return root_mean_squared_error(y_true, y_pred)

def train_svr(X_train, y_train, X_val, y_val):
    """
    Train SVR model with hyperparameter optimization using GridSearchCV.
    Uses StandardScaler in Pipeline.
    """
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])

    # Define grid search parameters
    param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto', 0.1, 1],
        'svr__kernel': ['rbf', 'linear']
    }

    # Combine train and val sets for PredefinedSplit
    X_combined = np.vstack((X_train, X_val))
    y_combined = np.concatenate((y_train, y_val))

    # -1 for train, 0 for validation
    test_fold = np.concatenate([-1 * np.ones(len(X_train)), np.zeros(len(X_val))])
    ps = PredefinedSplit(test_fold)

    grid = GridSearchCV(pipeline, param_grid, cv=ps, scoring='neg_root_mean_squared_error', n_jobs=-1)
    grid.fit(X_combined, y_combined)

    return grid.best_estimator_

def train_pls(X_train, y_train, X_val, y_val):
    """
    Train PLS model with hyperparameter optimization.
    Uses StandardScaler in Pipeline.
    """
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])

    # Max components is min(n_samples, n_features)
    max_components = min(X_train.shape[1], 10) # limit to 10 or n_features
    if max_components < 1:
        max_components = 1

    param_grid = {
        'pls__n_components': range(1, max_components + 1)
    }

    # Combine train and val sets for PredefinedSplit
    X_combined = np.vstack((X_train, X_val))
    y_combined = np.concatenate((y_train, y_val))

    # -1 for train, 0 for validation
    test_fold = np.concatenate([-1 * np.ones(len(X_train)), np.zeros(len(X_val))])
    ps = PredefinedSplit(test_fold)

    grid = GridSearchCV(pipeline, param_grid, cv=ps, scoring='neg_root_mean_squared_error', n_jobs=-1)
    grid.fit(X_combined, y_combined)

    return grid.best_estimator_

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1, dropout=0.0):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x shape: (batch_size, seq_length, input_size)
        out, _ = self.lstm(x)
        # Taking the last time step output
        out = self.fc(out[:, -1, :])
        return out

def create_sequences(X, y, seq_length):
    """
    Create sliding windows for LSTM.
    """
    xs = []
    ys = []
    for i in range(len(X) - seq_length):
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length])
    return np.array(xs), np.array(ys)

def train_lstm(X_train, y_train, X_val, y_val, X_test, y_test, max_epochs=50):
    """
    Train LSTM model with basic hyperparameter tuning via grid search.
    Preserves the best model state using copy.deepcopy.
    """
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train_scaled = scaler_X.fit_transform(X_train)
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).reshape(-1)

    X_val_scaled = scaler_X.transform(X_val)
    y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1)).reshape(-1)

    # We also need to scale test to create sequences properly to return the scaler and seq_len
    # But for actual test we do it outside. We just need to find best config.

    # Define hyperparameter grid
    seq_lengths = [3, 5]
    hidden_sizes = [32, 64]
    lrs = [0.01, 0.001]

    best_val_loss = float('inf')
    best_model_state = None
    best_params = {}
    best_seq_length = 3

    criterion = nn.MSELoss()

    for seq_len in seq_lengths:
        # Create sequences
        if len(X_train_scaled) <= seq_len or len(X_val_scaled) <= seq_len:
            continue

        X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train_scaled, seq_len)
        X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val_scaled, seq_len)

        train_dataset = TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32),
                                      torch.tensor(y_train_seq, dtype=torch.float32))
        val_dataset = TensorDataset(torch.tensor(X_val_seq, dtype=torch.float32),
                                    torch.tensor(y_val_seq, dtype=torch.float32))

        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

        input_size = X_train_seq.shape[2]

        for hidden_size in hidden_sizes:
            for lr in lrs:
                model = LSTMModel(input_size=input_size, hidden_size=hidden_size)
                optimizer = torch.optim.Adam(model.parameters(), lr=lr)

                # Training loop with early stopping logic
                current_best_val_loss_epoch = float('inf')
                current_best_model_state = None
                patience = 5
                patience_counter = 0

                for epoch in range(max_epochs):
                    model.train()
                    for batch_X, batch_y in train_loader:
                        optimizer.zero_grad()
                        outputs = model(batch_X)
                        # Flatten output and target for loss
                        loss = criterion(outputs.view(-1), batch_y.view(-1))
                        loss.backward()
                        optimizer.step()

                    model.eval()
                    val_loss = 0.0
                    with torch.no_grad():
                        for batch_X, batch_y in val_loader:
                            outputs = model(batch_X)
                            loss = criterion(outputs.view(-1), batch_y.view(-1))
                            val_loss += loss.item() * batch_X.size(0)
                    val_loss /= len(val_dataset)

                    if val_loss < current_best_val_loss_epoch:
                        current_best_val_loss_epoch = val_loss
                        current_best_model_state = copy.deepcopy(model.state_dict())
                        patience_counter = 0
                    else:
                        patience_counter += 1
                        if patience_counter >= patience:
                            break

                if current_best_val_loss_epoch < best_val_loss:
                    best_val_loss = current_best_val_loss_epoch
                    best_model_state = copy.deepcopy(current_best_model_state)
                    best_params = {'hidden_size': hidden_size, 'lr': lr, 'seq_length': seq_len}
                    best_seq_length = seq_len

    # Recreate the best model
    best_model = LSTMModel(input_size=X_train.shape[1], hidden_size=best_params['hidden_size'])
    best_model.load_state_dict(best_model_state)
    best_model.eval()

    return best_model, scaler_X, scaler_y, best_seq_length
