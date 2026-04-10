import numpy as np
import pandas as pd
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import copy

def train_evaluate_svr(X_train, y_train, X_val, y_val, X_test, y_test):
    """
    Trains SVR with hyperparameter tuning, evaluates on validation,
    and returns test predictions and RMSE.
    """
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])

    param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto', 0.1, 0.01]
    }

    # We use GridSearchCV but we can just fit it on the combined train+val
    # or just train since it uses CV. Here we will fit on train and evaluate on val
    # to be consistent with sequential splitting, but GridSearchCV uses K-Fold.
    # To truly use the specific val set for tuning we would use PredefinedSplit.
    # For simplicity and standard practice we just fit GridSearchCV on train set
    # and then evaluate on val and test.
    grid_search = GridSearchCV(pipeline, param_grid, scoring='neg_root_mean_squared_error', cv=3)
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    # Evaluate
    val_preds = best_model.predict(X_val)
    val_rmse = np.sqrt(mean_squared_error(y_val, val_preds))

    test_preds = best_model.predict(X_test)
    test_rmse = np.sqrt(mean_squared_error(y_test, test_preds))

    return best_model, test_preds, test_rmse, val_rmse

def train_evaluate_pls(X_train, y_train, X_val, y_val, X_test, y_test):
    """
    Trains PLS with hyperparameter tuning, evaluates on validation,
    and returns test predictions and RMSE.
    """
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])

    max_comp = min(X_train.shape[1], 10)
    if max_comp < 1:
        max_comp = 1

    param_grid = {
        'pls__n_components': list(range(1, max_comp + 1))
    }

    grid_search = GridSearchCV(pipeline, param_grid, scoring='neg_root_mean_squared_error', cv=3)
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    # Evaluate, applying flatten() as PLS predictions can be 2D array
    val_preds = best_model.predict(X_val).flatten()
    val_rmse = np.sqrt(mean_squared_error(y_val, val_preds))

    test_preds = best_model.predict(X_test).flatten()
    test_rmse = np.sqrt(mean_squared_error(y_test, test_preds))

    return best_model, test_preds, test_rmse, val_rmse

class TimeSeriesDataset(Dataset):
    def __init__(self, X, y, seq_length):
        self.X = X
        self.y = y
        self.seq_length = seq_length

    def __len__(self):
        return len(self.X) - self.seq_length

    def __getitem__(self, idx):
        return (
            torch.tensor(self.X[idx:idx+self.seq_length], dtype=torch.float32),
            torch.tensor(self.y[idx+self.seq_length], dtype=torch.float32)
        )

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def train_evaluate_lstm(X_train, y_train, X_val, y_val, X_test, y_test, scaler=None):
    """
    Trains LSTM with hyperparameter tuning, evaluates on validation,
    and returns test predictions and RMSE.
    """
    if scaler is None:
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        X_test_scaled = scaler.transform(X_test)
    else:
        X_train_scaled = X_train
        X_val_scaled = X_val
        X_test_scaled = X_test

    param_grid = {
        'hidden_size': [16, 32],
        'lr': [0.01, 0.001],
        'seq_length': [3, 5]
    }

    best_rmse = float('inf')
    best_model_state = None
    best_params = None
    best_seq_length = None

    for hidden_size in param_grid['hidden_size']:
        for lr in param_grid['lr']:
            for seq_length in param_grid['seq_length']:
                if len(X_train_scaled) <= seq_length or len(X_val_scaled) <= seq_length:
                    continue

                train_dataset = TimeSeriesDataset(X_train_scaled, y_train.values, seq_length)
                val_dataset = TimeSeriesDataset(X_val_scaled, y_val.values, seq_length)

                train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
                val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

                model = LSTMModel(input_size=X_train_scaled.shape[1], hidden_size=hidden_size)
                criterion = nn.MSELoss()
                optimizer = torch.optim.Adam(model.parameters(), lr=lr)

                patience = 10
                best_val_loss_epoch = float('inf')
                patience_counter = 0

                # Train for max 100 epochs with early stopping
                for epoch in range(100):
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
                            val_loss += criterion(outputs.view(-1), batch_y.view(-1)).item() * batch_X.size(0)
                    val_loss /= len(val_dataset)

                    if val_loss < best_val_loss_epoch:
                        best_val_loss_epoch = val_loss
                        patience_counter = 0
                        # Save the state for this hyperparameter setting
                        current_best_model_state = copy.deepcopy(model.state_dict())
                    else:
                        patience_counter += 1

                    if patience_counter >= patience:
                        break

                if best_val_loss_epoch < best_rmse:
                    best_rmse = best_val_loss_epoch
                    best_model_state = copy.deepcopy(current_best_model_state)
                    best_params = {'hidden_size': hidden_size, 'lr': lr, 'seq_length': seq_length}
                    best_seq_length = seq_length

    if best_model_state is None:
        raise ValueError("Could not train any LSTM model. Check data size and sequence lengths.")

    # Reconstruct best model to evaluate on test
    best_model = LSTMModel(input_size=X_train_scaled.shape[1], hidden_size=best_params['hidden_size'])
    best_model.load_state_dict(best_model_state)
    best_model.eval()

    # Evaluate on validation again just to get proper RMSE metrics
    val_dataset = TimeSeriesDataset(X_val_scaled, y_val.values, best_seq_length)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    val_preds = []
    val_true = []
    with torch.no_grad():
        for batch_X, batch_y in val_loader:
            outputs = best_model(batch_X)
            val_preds.extend(outputs.view(-1).tolist())
            val_true.extend(batch_y.view(-1).tolist())
    val_rmse = np.sqrt(mean_squared_error(val_true, val_preds))

    # Evaluate on test
    test_dataset = TimeSeriesDataset(X_test_scaled, y_test.values, best_seq_length)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    test_preds = []
    test_true = []
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            outputs = best_model(batch_X)
            test_preds.extend(outputs.view(-1).tolist())
            test_true.extend(batch_y.view(-1).tolist())
    test_rmse = np.sqrt(mean_squared_error(test_true, test_preds))

    # Pad predictions to match original test size since sliding window loses `seq_length` rows
    padded_test_preds = [np.nan] * best_seq_length + test_preds
    padded_test_preds = np.array(padded_test_preds)

    return best_model, padded_test_preds, test_rmse, val_rmse
