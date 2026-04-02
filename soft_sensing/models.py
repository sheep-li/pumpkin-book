import numpy as np
import copy
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import root_mean_squared_error

def train_svr(X_train, y_train, X_val, y_val):
    """Train SVR with hyperparameter optimization on validation set."""
    best_rmse = float('inf')
    best_model = None

    C_params = [0.1, 1.0, 10.0]
    gamma_params = ['scale', 'auto', 0.1, 0.01]

    for C in C_params:
        for gamma in gamma_params:
            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('svr', SVR(C=C, gamma=gamma))
            ])
            pipeline.fit(X_train, y_train)

            y_val_pred = pipeline.predict(X_val)
            rmse = root_mean_squared_error(y_val, y_val_pred)

            if rmse < best_rmse:
                best_rmse = rmse
                best_model = pipeline

    return best_model

def train_pls(X_train, y_train, X_val, y_val):
    """Train PLS with hyperparameter optimization on validation set."""
    best_rmse = float('inf')
    best_model = None

    # PLS components can't exceed number of features
    max_comp = min(X_train.shape[1], 10)
    # Ensure at least 1 component
    max_comp = max(1, max_comp)

    for n_comp in range(1, max_comp + 1):
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('pls', PLSRegression(n_components=n_comp))
        ])
        pipeline.fit(X_train, y_train)

        # PLS predict can return 2D array, we flatten it
        y_val_pred = pipeline.predict(X_val).flatten()
        rmse = root_mean_squared_error(y_val, y_val_pred)

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = pipeline

    return best_model

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x is (batch, seq_len, features)
        out, _ = self.lstm(x)
        # Take the output of the last time step
        out = self.fc(out[:, -1, :])
        return out

def create_sliding_windows(X, y, seq_length):
    """Create sliding windows for time-series data."""
    X_seq = []
    y_seq = []
    for i in range(len(X) - seq_length + 1):
        X_seq.append(X[i:i+seq_length])
        y_seq.append(y[i+seq_length-1])
    return np.array(X_seq), np.array(y_seq)

class LSTMRegressor:
    def __init__(self, seq_length=3, hidden_size=32, lr=0.001, epochs=50, batch_size=32):
        self.seq_length = seq_length
        self.hidden_size = hidden_size
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = None
        self.scaler = StandardScaler()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def fit(self, X_train, y_train, X_val, y_val):
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)

        # Create sequences
        # Ensure input length is enough for sequence length
        actual_seq_len = min(self.seq_length, len(X_train_scaled), len(X_val_scaled))
        if actual_seq_len < 1: actual_seq_len = 1

        X_train_seq, y_train_seq = create_sliding_windows(X_train_scaled, y_train, actual_seq_len)
        X_val_seq, y_val_seq = create_sliding_windows(X_val_scaled, y_val, actual_seq_len)

        if len(X_train_seq) == 0 or len(X_val_seq) == 0:
             # Fallback if sequences can't be created
             actual_seq_len = 1
             X_train_seq, y_train_seq = create_sliding_windows(X_train_scaled, y_train, actual_seq_len)
             X_val_seq, y_val_seq = create_sliding_windows(X_val_scaled, y_val, actual_seq_len)

        self.actual_seq_len = actual_seq_len

        # Convert to tensors
        train_dataset = TensorDataset(torch.FloatTensor(X_train_seq), torch.FloatTensor(y_train_seq))
        val_dataset = TensorDataset(torch.FloatTensor(X_val_seq), torch.FloatTensor(y_val_seq))

        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=False)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)

        # Initialize model
        input_size = X_train_scaled.shape[1]
        self.model = LSTMModel(input_size, self.hidden_size).to(self.device)

        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)

        best_val_loss = float('inf')
        best_model_state = None

        for epoch in range(self.epochs):
            self.model.train()
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)

                optimizer.zero_grad()
                outputs = self.model(batch_X)
                # Flatten dimensions with .view(-1)
                loss = criterion(outputs.view(-1), batch_y.view(-1))
                loss.backward()
                optimizer.step()

            # Validation
            self.model.eval()
            val_loss = 0
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                    outputs = self.model(batch_X)
                    loss = criterion(outputs.view(-1), batch_y.view(-1))
                    val_loss += loss.item()

            val_loss /= len(val_loader)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = copy.deepcopy(self.model.state_dict())

        # Restore best model
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)

    def predict(self, X):
        X_scaled = self.scaler.transform(X)

        # We need to pad the beginning to predict for all input points
        # Pad with the first value so we don't lose the first seq_length-1 predictions
        pad_size = self.actual_seq_len - 1
        if pad_size > 0:
            pad_values = np.repeat(X_scaled[0:1], pad_size, axis=0)
            X_scaled_padded = np.vstack([pad_values, X_scaled])
        else:
            X_scaled_padded = X_scaled

        # Dummy y for windowing
        y_dummy = np.zeros(len(X_scaled_padded))

        X_seq, _ = create_sliding_windows(X_scaled_padded, y_dummy, self.actual_seq_len)

        self.model.eval()
        with torch.no_grad():
            tensor_X = torch.FloatTensor(X_seq).to(self.device)
            preds = self.model(tensor_X).cpu().numpy()

        return preds.flatten()

def train_lstm(X_train, y_train, X_val, y_val):
    """Train PyTorch LSTM with hyperparameter optimization on validation set."""
    best_rmse = float('inf')
    best_model = None

    hidden_sizes = [16, 32]
    learning_rates = [0.001, 0.01]
    seq_lengths = [3, 5]

    for hidden_size in hidden_sizes:
        for lr in learning_rates:
            for seq_len in seq_lengths:
                model = LSTMRegressor(seq_length=seq_len, hidden_size=hidden_size, lr=lr, epochs=30)
                model.fit(X_train, y_train, X_val, y_val)

                y_val_pred = model.predict(X_val)
                # Align lengths if needed due to padding issues, though padding handles it
                min_len = min(len(y_val), len(y_val_pred))
                rmse = root_mean_squared_error(y_val[-min_len:], y_val_pred[-min_len:])

                if rmse < best_rmse:
                    best_rmse = rmse
                    best_model = model

    return best_model
