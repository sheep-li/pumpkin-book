import pandas as pd
import numpy as np
import copy
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import root_mean_squared_error
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# SVR Implementation
def train_tune_svr(X_train, y_train, X_val, y_val):
    """
    Trains and tunes an SVR model using a Pipeline with StandardScaler.
    Performs grid search on the validation set.
    """
    best_rmse = float('inf')
    best_model = None

    C_values = [0.1, 1, 10]
    gamma_values = ['scale', 'auto', 0.1, 1]

    for C in C_values:
        for gamma in gamma_values:
            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('svr', SVR(C=C, gamma=gamma))
            ])

            pipeline.fit(X_train, y_train)
            val_preds = pipeline.predict(X_val)
            rmse = root_mean_squared_error(y_val, val_preds)

            if rmse < best_rmse:
                best_rmse = rmse
                best_model = pipeline

    return best_model

# PLS Implementation
def train_tune_pls(X_train, y_train, X_val, y_val):
    """
    Trains and tunes a PLS Regression model using a Pipeline with StandardScaler.
    Tunes the number of components on the validation set.
    """
    best_rmse = float('inf')
    best_model = None

    max_components = min(X_train.shape[1], 10)

    for n_components in range(1, max_components + 1):
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('pls', PLSRegression(n_components=n_components))
        ])

        pipeline.fit(X_train, y_train)
        val_preds = pipeline.predict(X_val).flatten() # Use flatten to avoid 2D array warnings
        rmse = root_mean_squared_error(y_val, val_preds)

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = pipeline

    return best_model

# PyTorch LSTM Implementation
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
    """
    Creates sequences for LSTM training using sliding windows.
    """
    xs, ys = [], []
    for i in range(len(X) - seq_length):
        xs.append(X.iloc[i:(i + seq_length)].values)
        ys.append(y.iloc[i + seq_length])
    return np.array(xs), np.array(ys)

def train_tune_lstm(X_train, y_train, X_val, y_val):
    """
    Trains and tunes a PyTorch LSTM model.
    Performs grid search tuning for hidden size, learning rate, and seq_length on the validation set.
    """
    # Scale data before passing to PyTorch
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train_scaled = pd.DataFrame(scaler_X.fit_transform(X_train), columns=X_train.columns)
    X_val_scaled = pd.DataFrame(scaler_X.transform(X_val), columns=X_val.columns)

    y_train_scaled = pd.Series(scaler_y.fit_transform(y_train.values.reshape(-1, 1)).flatten(), name=y_train.name)
    y_val_scaled = pd.Series(scaler_y.transform(y_val.values.reshape(-1, 1)).flatten(), name=y_val.name)

    best_val_loss = float('inf')
    best_model_state = None
    best_params = {}

    seq_lengths = [3, 5]
    hidden_sizes = [16, 32]
    learning_rates = [0.001, 0.01]
    epochs = 50
    batch_size = 32

    input_size = X_train.shape[1]

    for seq_length in seq_lengths:
        X_seq_train, y_seq_train = create_sequences(X_train_scaled, y_train_scaled, seq_length)
        X_seq_val, y_seq_val = create_sequences(X_val_scaled, y_val_scaled, seq_length)

        if len(X_seq_train) == 0 or len(X_seq_val) == 0:
            continue

        train_dataset = TensorDataset(torch.Tensor(X_seq_train), torch.Tensor(y_seq_train))
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        val_inputs = torch.Tensor(X_seq_val)
        val_targets = torch.Tensor(y_seq_val)

        for hidden_size in hidden_sizes:
            for lr in learning_rates:
                model = LSTMModel(input_size, hidden_size)
                criterion = nn.MSELoss()
                optimizer = optim.Adam(model.parameters(), lr=lr)

                for epoch in range(epochs):
                    model.train()
                    for batch_X, batch_y in train_loader:
                        optimizer.zero_grad()
                        outputs = model(batch_X)
                        loss = criterion(outputs.view(-1), batch_y.view(-1))
                        loss.backward()
                        optimizer.step()

                model.eval()
                with torch.no_grad():
                    val_outputs = model(val_inputs)
                    val_loss = criterion(val_outputs.view(-1), val_targets.view(-1)).item()

                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_model_state = copy.deepcopy(model.state_dict())
                        best_params = {
                            'seq_length': seq_length,
                            'hidden_size': hidden_size,
                            'input_size': input_size
                        }

    # Create final model with best params
    best_model = LSTMModel(best_params['input_size'], best_params['hidden_size'])
    best_model.load_state_dict(best_model_state)

    return best_model, best_params, scaler_X, scaler_y
