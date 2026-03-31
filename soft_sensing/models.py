import copy
import numpy as np
import pandas as pd
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
import torch.optim as optim

def root_mean_squared_error(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

class SVRModel:
    def __init__(self):
        self.model = Pipeline([
            ('scaler', StandardScaler()),
            ('svr', SVR())
        ])

    def train(self, X_train, y_train, X_val, y_val):
        best_rmse = float('inf')
        best_model = None

        C_range = [0.1, 1, 10]
        gamma_range = ['scale', 'auto']

        for C in C_range:
            for gamma in gamma_range:
                model = Pipeline([
                    ('scaler', StandardScaler()),
                    ('svr', SVR(C=C, gamma=gamma))
                ])
                model.fit(X_train, y_train)
                preds = model.predict(X_val)
                rmse = root_mean_squared_error(y_val, preds)

                if rmse < best_rmse:
                    best_rmse = rmse
                    best_model = copy.deepcopy(model)

        self.model = best_model
        return best_rmse

    def predict(self, X):
        return self.model.predict(X)

class PLSModel:
    def __init__(self):
        self.model = Pipeline([
            ('scaler', StandardScaler()),
            ('pls', PLSRegression())
        ])

    def train(self, X_train, y_train, X_val, y_val):
        best_rmse = float('inf')
        best_model = None

        max_comp = min(X_train.shape[1], 10)
        n_components_range = range(1, max_comp + 1)

        for n_components in n_components_range:
            model = Pipeline([
                ('scaler', StandardScaler()),
                ('pls', PLSRegression(n_components=n_components))
            ])
            model.fit(X_train, y_train)
            preds = model.predict(X_val).flatten()
            rmse = root_mean_squared_error(y_val, preds)

            if rmse < best_rmse:
                best_rmse = rmse
                best_model = copy.deepcopy(model)

        self.model = best_model
        return best_rmse

    def predict(self, X):
        return self.model.predict(X).flatten()


class PyTorchLSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.linear = nn.Linear(hidden_size, 1)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        out = self.linear(lstm_out[:, -1, :])
        return out.view(-1)


class LSTMModel:
    def __init__(self):
        self.model = None
        self.seq_length = 3
        self.scaler = StandardScaler()

    def create_sequences(self, X, y, seq_length):
        xs, ys = [], []
        for i in range(len(X) - seq_length):
            x = X[i:(i + seq_length)]
            xs.append(x)
            ys.append(y[i + seq_length])
        return np.array(xs), np.array(ys)

    def train(self, X_train, y_train, X_val, y_val):
        best_rmse = float('inf')
        best_model = None
        best_seq_length = 3

        hidden_sizes = [16, 32]
        seq_lengths = [2, 3]
        learning_rates = [0.01, 0.001]

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)

        for seq_length in seq_lengths:
            X_seq_train, y_seq_train = self.create_sequences(X_train_scaled, y_train, seq_length)
            X_seq_val, y_seq_val = self.create_sequences(X_val_scaled, y_val, seq_length)

            if len(X_seq_train) == 0 or len(X_seq_val) == 0:
                continue

            X_train_t = torch.tensor(X_seq_train, dtype=torch.float32)
            y_train_t = torch.tensor(y_seq_train, dtype=torch.float32).view(-1)
            X_val_t = torch.tensor(X_seq_val, dtype=torch.float32)
            y_val_t = torch.tensor(y_seq_val, dtype=torch.float32).view(-1)

            for hidden_size in hidden_sizes:
                for lr in learning_rates:
                    model = PyTorchLSTMModel(X_train.shape[1], hidden_size)
                    optimizer = optim.Adam(model.parameters(), lr=lr)
                    criterion = nn.MSELoss()

                    epochs = 50
                    for epoch in range(epochs):
                        model.train()
                        optimizer.zero_grad()
                        output = model(X_train_t)
                        loss = criterion(output, y_train_t)
                        loss.backward()
                        optimizer.step()

                    model.eval()
                    with torch.no_grad():
                        val_preds = model(X_val_t)
                        val_loss = criterion(val_preds, y_val_t)
                        rmse = np.sqrt(val_loss.item())

                    if rmse < best_rmse:
                        best_rmse = rmse
                        best_model = copy.deepcopy(model)
                        best_seq_length = seq_length

        self.model = best_model
        self.seq_length = best_seq_length
        return best_rmse

    def predict(self, X):
        if len(X) <= self.seq_length:
            return np.zeros(len(X))

        X_scaled = self.scaler.transform(X)
        X_seq, _ = self.create_sequences(X_scaled, np.zeros(len(X)), self.seq_length)

        X_t = torch.tensor(X_seq, dtype=torch.float32)

        self.model.eval()
        with torch.no_grad():
            preds = self.model(X_t).numpy()

        # Pad the beginning with the first prediction
        padded_preds = np.pad(preds, (self.seq_length, 0), 'edge')
        return padded_preds
