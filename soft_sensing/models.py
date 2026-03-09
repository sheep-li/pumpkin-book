import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVR
from sklearn.metrics import root_mean_squared_error

def train_pls(X_train, y_train, X_val, y_val, max_components=None):
    """
    Trains and tunes PLS model.
    """
    if max_components is None:
        max_components = min(10, X_train.shape[1])

    best_rmse = float('inf')
    best_model = None
    best_comp = 1

    for n_comp in range(1, max_components + 1):
        pls = PLSRegression(n_components=n_comp)
        pls.fit(X_train, y_train)

        preds = pls.predict(X_val).flatten()
        rmse = root_mean_squared_error(y_val, preds)

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = pls
            best_comp = n_comp

    print(f"Best PLS components: {best_comp} (Val RMSE: {best_rmse:.4f})")
    return best_model

def train_svr(X_train, y_train, X_val, y_val):
    """
    Trains and tunes SVR model.
    """
    C_values = [0.1, 1, 10, 100]
    epsilon_values = [0.01, 0.1, 0.2, 0.5]

    best_rmse = float('inf')
    best_model = None
    best_params = {}

    for C in C_values:
        for epsilon in epsilon_values:
            svr = SVR(C=C, epsilon=epsilon)
            svr.fit(X_train, y_train)

            preds = svr.predict(X_val)
            rmse = root_mean_squared_error(y_val, preds)

            if rmse < best_rmse:
                best_rmse = rmse
                best_model = svr
                best_params = {'C': C, 'epsilon': epsilon}

    print(f"Best SVR params: {best_params} (Val RMSE: {best_rmse:.4f})")
    return best_model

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
    xs, ys = [], []
    # Make sure we use X up to time t to predict y at time t
    # i.e. X[i : i+seq_length] to predict y[i+seq_length-1]
    for i in range(len(X) - seq_length + 1):
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length - 1])
    return np.array(xs), np.array(ys)

def train_lstm(X_train, y_train, X_val, y_val, seq_length=5, epochs=50, batch_size=16):
    """
    Trains and tunes LSTM model.
    """
    if len(X_train) <= seq_length:
        print("Warning: training data too short for sequence length. LSTM not trained.")
        return None, seq_length

    X_train_seq, y_train_seq = create_sequences(X_train, y_train, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val, y_val, seq_length)

    if len(X_val_seq) == 0:
         print("Warning: validation data too short for sequence length. LSTM not trained.")
         return None, seq_length

    # Convert to PyTorch tensors
    X_train_tensor = torch.tensor(X_train_seq, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train_seq, dtype=torch.float32).unsqueeze(-1)
    X_val_tensor = torch.tensor(X_val_seq, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val_seq, dtype=torch.float32).unsqueeze(-1)

    train_data = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)

    input_size = X_train.shape[1]

    hidden_sizes = [16, 32]
    best_rmse = float('inf')
    best_model_state = None
    best_hidden = None

    for hidden_size in hidden_sizes:
        model = LSTMModel(input_size=input_size, hidden_size=hidden_size)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

        for epoch in range(epochs):
            model.train()
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                output = model(batch_X)
                loss = criterion(output, batch_y)
                loss.backward()
                optimizer.step()

        model.eval()
        with torch.no_grad():
             val_preds = model(X_val_tensor)
             val_loss = criterion(val_preds, y_val_tensor)
             val_rmse = torch.sqrt(val_loss).item()

        if val_rmse < best_rmse:
            best_rmse = val_rmse
            best_model_state = copy.deepcopy(model.state_dict())
            best_hidden = hidden_size

    print(f"Best LSTM hidden size: {best_hidden} (Val RMSE: {best_rmse:.4f})")

    best_model = LSTMModel(input_size=input_size, hidden_size=best_hidden)
    best_model.load_state_dict(best_model_state)
    best_model.eval()

    return best_model, seq_length
