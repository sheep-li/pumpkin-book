import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import root_mean_squared_error

def train_svr(X_train, y_train, X_val, y_val):
    """Train SVR with grid search on validation set."""
    best_rmse = float('inf')
    best_model = None

    # Simple grid search
    for C in [0.1, 1, 10]:
        for epsilon in [0.01, 0.1, 0.2]:
            model = Pipeline([
                ('scaler', StandardScaler()),
                ('svr', SVR(C=C, epsilon=epsilon))
            ])
            model.fit(X_train, y_train)

            y_pred = model.predict(X_val)
            rmse = root_mean_squared_error(y_val, y_pred)

            if rmse < best_rmse:
                best_rmse = rmse
                best_model = copy.deepcopy(model)

    return best_model

def train_pls(X_train, y_train, X_val, y_val):
    """Train PLS with grid search on validation set."""
    best_rmse = float('inf')
    best_model = None
    max_comp = min(X_train.shape[1], 10)
    if max_comp < 1:
        max_comp = 1

    for n_components in range(1, max_comp + 1):
        model = Pipeline([
            ('scaler', StandardScaler()),
            ('pls', PLSRegression(n_components=n_components))
        ])
        model.fit(X_train, y_train)

        y_pred = model.predict(X_val)
        rmse = root_mean_squared_error(y_val, y_pred)

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = copy.deepcopy(model)

    return best_model


class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out


def create_sliding_windows(X, y, seq_length):
    """Create sliding windows for LSTM."""
    X_seq = []
    y_seq = []
    for i in range(len(X) - seq_length + 1):
        X_seq.append(X.iloc[i:i+seq_length].values if isinstance(X, pd.DataFrame) else X[i:i+seq_length])
        y_seq.append(y.iloc[i+seq_length-1] if isinstance(y, pd.Series) else y[i+seq_length-1])
    return np.array(X_seq), np.array(y_seq)


def train_lstm(X_train, y_train, X_val, y_val):
    """Train LSTM with hyperparameter search based on validation set."""
    best_rmse = float('inf')
    best_model_state = None
    best_seq_len = 3
    best_scaler = None

    for seq_len in [3, 5]:
        for hidden_size in [16, 32]:
            for lr in [0.01, 0.001]:
                if len(X_train) < seq_len or len(X_val) < seq_len:
                    continue

                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                X_val_scaled = scaler.transform(X_val)

                X_train_seq, y_train_seq = create_sliding_windows(X_train_scaled, y_train, seq_len)
                X_val_seq, y_val_seq = create_sliding_windows(X_val_scaled, y_val, seq_len)

                train_dataset = TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32),
                                              torch.tensor(y_train_seq, dtype=torch.float32))
                train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)

                model = LSTMModel(input_size=X_train.shape[1], hidden_size=hidden_size)
                criterion = nn.MSELoss()
                optimizer = torch.optim.Adam(model.parameters(), lr=lr)

                patience = 10
                best_val_loss = float('inf')
                epochs_no_improve = 0
                best_epoch_state = None

                for epoch in range(50):
                    model.train()
                    for batch_X, batch_y in train_loader:
                        optimizer.zero_grad()
                        outputs = model(batch_X)
                        loss = criterion(outputs.view(-1), batch_y.view(-1))
                        loss.backward()
                        optimizer.step()

                    model.eval()
                    with torch.no_grad():
                        val_outputs = model(torch.tensor(X_val_seq, dtype=torch.float32))
                        val_loss = criterion(val_outputs.view(-1), torch.tensor(y_val_seq, dtype=torch.float32).view(-1)).item()

                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_epoch_state = copy.deepcopy(model.state_dict())
                        epochs_no_improve = 0
                    else:
                        epochs_no_improve += 1

                    if epochs_no_improve == patience:
                        break

                model.load_state_dict(best_epoch_state)
                model.eval()
                with torch.no_grad():
                    val_preds = model(torch.tensor(X_val_seq, dtype=torch.float32))
                    # .view(-1) to match flat y array
                    val_rmse = root_mean_squared_error(y_val_seq, val_preds.numpy().flatten())

                if val_rmse < best_rmse:
                    best_rmse = val_rmse
                    best_model_state = best_epoch_state
                    best_seq_len = seq_len
                    best_scaler = copy.deepcopy(scaler)
                    best_model_config = {'hidden_size': hidden_size, 'lr': lr}

    # Reconstruct the best model to return
    best_model = LSTMModel(input_size=X_train.shape[1], hidden_size=best_model_config['hidden_size'])
    best_model.load_state_dict(best_model_state)

    class LSTMPredictor:
        def __init__(self, model, scaler, seq_len):
            self.model = model
            self.scaler = scaler
            self.seq_len = seq_len
            self.model.eval()

        def predict(self, X):
            X_scaled = self.scaler.transform(X)
            # Dummy y for sequence creation
            dummy_y = np.zeros(len(X))
            X_seq, _ = create_sliding_windows(X_scaled, dummy_y, self.seq_len)

            with torch.no_grad():
                preds = self.model(torch.tensor(X_seq, dtype=torch.float32)).numpy().flatten()

            # Since sliding window reduces the number of outputs, we pad the beginning
            padded_preds = np.pad(preds, (self.seq_len - 1, 0), mode='edge')
            return padded_preds

    return LSTMPredictor(best_model, best_scaler, best_seq_len)
