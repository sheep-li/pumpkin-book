import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import copy
from sklearn.metrics import root_mean_squared_error
from sklearn.preprocessing import StandardScaler
import itertools

def create_sliding_windows(X, y, seq_length):
    """
    Creates sliding windows for time-series data.
    """
    X_windows = []
    y_windows = []

    for i in range(len(X) - seq_length):
        X_windows.append(X[i:i + seq_length])
        y_windows.append(y[i + seq_length])

    return np.array(X_windows), np.array(y_windows)

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.linear = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.linear(out[:, -1, :])
        return out

def train_lstm(X_train, y_train, X_val, y_val, input_size, hidden_size, lr, epochs=50, patience=10):
    model = LSTMModel(input_size, hidden_size)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val, dtype=torch.float32).view(-1, 1)

    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    best_val_loss = float('inf')
    best_model_state = None
    patience_counter = 0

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
            val_outputs = model(X_val_tensor)
            val_loss = criterion(val_outputs.view(-1), y_val_tensor.view(-1)).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    return model, best_val_loss

def optimize_lstm(X_train, y_train, X_val, y_val):
    best_rmse = float('inf')
    best_params = None
    best_model = None
    best_scaler = None
    best_seq_length = None

    seq_lengths = [3, 5]
    hidden_sizes = [16, 32]
    learning_rates = [0.01, 0.001]

    for seq_length, hidden_size, lr in itertools.product(seq_lengths, hidden_sizes, learning_rates):
        if len(X_train) <= seq_length or len(X_val) <= seq_length:
            continue

        # Standardize data
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        X_train_win, y_train_win = create_sliding_windows(X_train_scaled, y_train, seq_length)
        X_val_win, y_val_win = create_sliding_windows(X_val_scaled, y_val, seq_length)

        if len(X_train_win) == 0 or len(X_val_win) == 0:
            continue

        input_size = X_train_win.shape[2]

        model, _ = train_lstm(X_train_win, y_train_win, X_val_win, y_val_win, input_size, hidden_size, lr)

        model.eval()
        with torch.no_grad():
            X_val_tensor = torch.tensor(X_val_win, dtype=torch.float32)
            preds = model(X_val_tensor).numpy().flatten()
            rmse = root_mean_squared_error(y_val_win, preds)

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model
            best_scaler = scaler
            best_seq_length = seq_length
            best_params = {'seq_length': seq_length, 'hidden_size': hidden_size, 'lr': lr}

    return best_model, best_scaler, best_seq_length, best_rmse
