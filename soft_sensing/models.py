import numpy as np
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.optim as optim

class BaseModel:
    def __init__(self):
        self.model = None
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()

    def fit(self, X_train, y_train, X_val, y_val):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError

class SVRWrapper(BaseModel):
    def fit(self, X_train, y_train, X_val, y_val):
        X_train_scaled = self.scaler_X.fit_transform(X_train)
        y_train_scaled = self.scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
        X_val_scaled = self.scaler_X.transform(X_val)
        y_val_scaled = self.scaler_y.transform(y_val.reshape(-1, 1)).flatten()

        best_rmse = float('inf')
        best_model = None

        # Hyperparameter tuning
        for C in [0.1, 1, 10]:
            for epsilon in [0.01, 0.1, 0.2]:
                model = SVR(C=C, epsilon=epsilon)
                model.fit(X_train_scaled, y_train_scaled)
                preds = model.predict(X_val_scaled)
                rmse = np.sqrt(mean_squared_error(y_val_scaled, preds))

                if rmse < best_rmse:
                    best_rmse = rmse
                    best_model = model

        self.model = best_model

    def predict(self, X):
        X_scaled = self.scaler_X.transform(X)
        preds_scaled = self.model.predict(X_scaled)
        return self.scaler_y.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()

class PLSWrapper(BaseModel):
    def fit(self, X_train, y_train, X_val, y_val):
        X_train_scaled = self.scaler_X.fit_transform(X_train)
        y_train_scaled = self.scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
        X_val_scaled = self.scaler_X.transform(X_val)
        y_val_scaled = self.scaler_y.transform(y_val.reshape(-1, 1)).flatten()

        best_rmse = float('inf')
        best_model = None

        max_comp = min(X_train.shape[1], 10)
        if max_comp < 1:
            max_comp = 1

        for n_comp in range(1, max_comp + 1):
            model = PLSRegression(n_components=n_comp)
            model.fit(X_train_scaled, y_train_scaled)
            preds = model.predict(X_val_scaled).flatten()
            rmse = np.sqrt(mean_squared_error(y_val_scaled, preds))

            if rmse < best_rmse:
                best_rmse = rmse
                best_model = model

        self.model = best_model

    def predict(self, X):
        X_scaled = self.scaler_X.transform(X)
        preds_scaled = self.model.predict(X_scaled).flatten()
        return self.scaler_y.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

class LSTMWrapper(BaseModel):
    def __init__(self, seq_length=5):
        super().__init__()
        self.seq_length = seq_length
        self.hidden_size = 32
        self.lr = 0.01
        self.epochs = 50

    def _create_sequences(self, X, y=None):
        Xs = []
        ys = []
        for i in range(len(X)):
            if i < self.seq_length - 1:
                # Pad with the first element
                pad = np.repeat(X[0:1], self.seq_length - 1 - i, axis=0)
                seq = np.vstack([pad, X[:i+1]])
            else:
                seq = X[i - self.seq_length + 1: i + 1]
            Xs.append(seq)
            if y is not None:
                ys.append(y[i])

        if y is not None:
            return np.array(Xs), np.array(ys)
        return np.array(Xs)

    def fit(self, X_train, y_train, X_val, y_val):
        X_train_scaled = self.scaler_X.fit_transform(X_train)
        y_train_scaled = self.scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()

        X_val_scaled = self.scaler_X.transform(X_val)
        y_val_scaled = self.scaler_y.transform(y_val.reshape(-1, 1)).flatten()

        X_seq_train, y_seq_train = self._create_sequences(X_train_scaled, y_train_scaled)
        X_seq_val, y_seq_val = self._create_sequences(X_val_scaled, y_val_scaled)

        X_train_t = torch.tensor(X_seq_train, dtype=torch.float32)
        y_train_t = torch.tensor(y_seq_train, dtype=torch.float32).view(-1, 1)
        X_val_t = torch.tensor(X_seq_val, dtype=torch.float32)
        y_val_t = torch.tensor(y_seq_val, dtype=torch.float32).view(-1, 1)

        input_size = X_train_t.shape[2]

        best_val_loss = float('inf')
        best_model_state = None

        # Hyperparameter tuning
        for hidden_size in [16, 32]:
            for lr in [0.01, 0.001]:
                model = LSTMModel(input_size, hidden_size)
                criterion = nn.MSELoss()
                optimizer = optim.Adam(model.parameters(), lr=lr)

                for epoch in range(self.epochs):
                    model.train()
                    optimizer.zero_grad()
                    outputs = model(X_train_t)
                    loss = criterion(outputs, y_train_t)
                    loss.backward()
                    optimizer.step()

                model.eval()
                with torch.no_grad():
                    val_outputs = model(X_val_t)
                    val_loss = criterion(val_outputs, y_val_t).item()

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    self.hidden_size = hidden_size
                    self.lr = lr
                    best_model_state = model.state_dict()

        self.model = LSTMModel(input_size, self.hidden_size)
        self.model.load_state_dict(best_model_state)

    def predict(self, X):
        X_scaled = self.scaler_X.transform(X)
        X_seq = self._create_sequences(X_scaled)

        X_t = torch.tensor(X_seq, dtype=torch.float32)

        self.model.eval()
        with torch.no_grad():
            preds_scaled = self.model(X_t).numpy()

        preds = self.scaler_y.inverse_transform(preds_scaled).flatten()
        return preds
