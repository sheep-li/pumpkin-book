import numpy as np
import pandas as pd
import copy
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import root_mean_squared_error
import torch
import torch.nn as nn

class TraditionalModelOptimizer:
    def __init__(self, model_type='svr'):
        self.model_type = model_type
        self.best_model = None
        self.best_rmse = float('inf')
        self.best_params = {}

    def optimize(self, X_train, y_train, X_val, y_val):
        if self.model_type == 'svr':
            param_grid = [
                {'C': 0.1, 'gamma': 'scale'},
                {'C': 1, 'gamma': 'scale'},
                {'C': 10, 'gamma': 'scale'},
                {'C': 0.1, 'gamma': 'auto'},
                {'C': 1, 'gamma': 'auto'},
                {'C': 10, 'gamma': 'auto'}
            ]
        elif self.model_type == 'pls':
            max_comp = min(10, X_train.shape[1])
            param_grid = [{'n_components': i} for i in range(1, max_comp + 1)]
        else:
            raise ValueError("Unsupported model type")

        for params in param_grid:
            if self.model_type == 'svr':
                model = Pipeline([
                    ('scaler', StandardScaler()),
                    ('svr', SVR(**params))
                ])
            else:
                model = Pipeline([
                    ('scaler', StandardScaler()),
                    ('pls', PLSRegression(**params))
                ])

            model.fit(X_train, y_train)

            preds = model.predict(X_val)
            if self.model_type == 'pls':
                preds = preds.flatten()

            rmse = root_mean_squared_error(y_val, preds)

            if rmse < self.best_rmse:
                self.best_rmse = rmse
                self.best_model = model
                self.best_params = params

        return self.best_model, self.best_rmse, self.best_params

    def predict(self, X):
        preds = self.best_model.predict(X)
        if self.model_type == 'pls':
            preds = preds.flatten()
        return preds

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)

        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out

def create_sequences(X, y, seq_length):
    xs = []
    ys = []
    for i in range(len(X) - seq_length):
        xs.append(X.iloc[i:(i + seq_length)].values)
        ys.append(y.iloc[i + seq_length])
    return np.array(xs), np.array(ys)

class LSTMOptimizer:
    def __init__(self):
        self.best_model = None
        self.best_rmse = float('inf')
        self.best_params = {}
        self.scaler = StandardScaler()

    def optimize(self, X_train, y_train, X_val, y_val):
        self.scaler.fit(X_train)

        param_grid = [
            {'hidden_size': 16, 'lr': 0.01, 'seq_length': 3},
            {'hidden_size': 32, 'lr': 0.01, 'seq_length': 3},
            {'hidden_size': 16, 'lr': 0.001, 'seq_length': 3},
            {'hidden_size': 32, 'lr': 0.001, 'seq_length': 3},
            {'hidden_size': 16, 'lr': 0.01, 'seq_length': 5},
            {'hidden_size': 32, 'lr': 0.01, 'seq_length': 5}
        ]

        X_train_scaled = pd.DataFrame(self.scaler.transform(X_train), columns=X_train.columns)
        X_val_scaled = pd.DataFrame(self.scaler.transform(X_val), columns=X_val.columns)

        for params in param_grid:
            seq_length = params['seq_length']

            if len(X_train_scaled) <= seq_length or len(X_val_scaled) <= seq_length:
                continue

            X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train, seq_length)
            X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val, seq_length)

            X_train_t = torch.tensor(X_train_seq, dtype=torch.float32)
            y_train_t = torch.tensor(y_train_seq, dtype=torch.float32)
            X_val_t = torch.tensor(X_val_seq, dtype=torch.float32)
            y_val_t = torch.tensor(y_val_seq, dtype=torch.float32)

            model = LSTMModel(input_size=X_train.shape[1], hidden_size=params['hidden_size'])
            criterion = nn.MSELoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=params['lr'])

            epochs = 50
            best_val_loss = float('inf')
            best_model_state = None

            for epoch in range(epochs):
                model.train()
                optimizer.zero_grad()
                outputs = model(X_train_t)
                loss = criterion(outputs.view(-1), y_train_t.view(-1))
                loss.backward()
                optimizer.step()

                model.eval()
                with torch.no_grad():
                    val_outputs = model(X_val_t)
                    val_loss = criterion(val_outputs.view(-1), y_val_t.view(-1)).item()

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_model_state = copy.deepcopy(model.state_dict())

            if best_model_state is not None:
                model.load_state_dict(best_model_state)
                model.eval()
                with torch.no_grad():
                    val_preds = model(X_val_t).numpy().flatten()
                    rmse = root_mean_squared_error(y_val_t.numpy().flatten(), val_preds)

                if rmse < self.best_rmse:
                    self.best_rmse = rmse
                    self.best_model = copy.deepcopy(model)
                    self.best_params = params

        return self.best_model, self.best_rmse, self.best_params

    def predict(self, X, y):
        # Requires y to construct the sequence properly for testing,
        # normally you pad or just test on valid sequences
        seq_length = self.best_params['seq_length']
        X_scaled = pd.DataFrame(self.scaler.transform(X), columns=X.columns)
        X_seq, _ = create_sequences(X_scaled, y, seq_length)

        if len(X_seq) == 0:
            return np.array([])

        X_t = torch.tensor(X_seq, dtype=torch.float32)

        self.best_model.eval()
        with torch.no_grad():
            preds = self.best_model(X_t).numpy().flatten()

        # Pad with NaNs for the first seq_length samples to align with original dataframe size
        padded_preds = np.pad(preds, (seq_length, 0), constant_values=np.nan)
        return padded_preds
