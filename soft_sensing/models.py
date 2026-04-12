import numpy as np
import copy
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

def train_svr(X_train, y_train, X_val, y_val):
    """
    Train SVR using StandardScaler and SVR in a Pipeline, with hyperparameter optimization on validation set.
    """
    best_rmse = float('inf')
    best_model = None

    C_values = [0.1, 1.0, 10.0]
    gamma_values = ['scale', 'auto']

    for C in C_values:
        for gamma in gamma_values:
            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('svr', SVR(C=C, gamma=gamma))
            ])
            pipeline.fit(X_train, y_train)

            val_preds = pipeline.predict(X_val)
            rmse = np.sqrt(mean_squared_error(y_val, val_preds))

            if rmse < best_rmse:
                best_rmse = rmse
                best_model = pipeline

    return best_model

def train_pls(X_train, y_train, X_val, y_val):
    """
    Train PLS using StandardScaler and PLSRegression in a Pipeline, with hyperparameter optimization on validation set.
    """
    best_rmse = float('inf')
    best_model = None

    max_components = min(X_train.shape[1], 10)
    if max_components < 1:
        max_components = 1

    for n_components in range(1, max_components + 1):
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('pls', PLSRegression(n_components=n_components))
        ])
        pipeline.fit(X_train, y_train)

        # apply .flatten() to predictions
        val_preds = pipeline.predict(X_val).flatten()
        rmse = np.sqrt(mean_squared_error(y_val, val_preds))

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = pipeline

    return best_model

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def create_sequences(X, y, seq_length):
    xs, ys = [], []
    for i in range(len(X) - seq_length + 1):
        xs.append(X[i:i+seq_length])
        ys.append(y[i+seq_length-1])
    return np.array(xs), np.array(ys)

def train_lstm(X_train, y_train, X_val, y_val):
    """
    Train PyTorch LSTM with sliding windows, early stopping using copy.deepcopy.
    """
    best_val_loss = float('inf')
    best_model = None
    best_seq_length = 3
    best_scaler = None

    seq_lengths = [3, 5]

    for seq_length in seq_lengths:
        if len(X_train) <= seq_length or len(X_val) <= seq_length:
            continue

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train.values if hasattr(y_train, 'values') else y_train, seq_length)
        X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val.values if hasattr(y_val, 'values') else y_val, seq_length)

        train_dataset = TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32), torch.tensor(y_train_seq, dtype=torch.float32))
        val_dataset = TensorDataset(torch.tensor(X_val_seq, dtype=torch.float32), torch.tensor(y_val_seq, dtype=torch.float32))

        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

        model = LSTMModel(input_size=X_train.shape[1], hidden_size=64)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

        epochs = 50
        patience = 5
        epochs_no_improve = 0

        model_best_state = None
        model_best_val_loss = float('inf')

        for epoch in range(epochs):
            model.train()
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_X)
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

            if val_loss < model_best_val_loss:
                model_best_val_loss = val_loss
                model_best_state = copy.deepcopy(model.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if epochs_no_improve >= patience:
                break

        if model_best_val_loss < best_val_loss:
            best_val_loss = model_best_val_loss
            model.load_state_dict(model_best_state)
            best_model = model
            best_seq_length = seq_length
            best_scaler = scaler

    # Wrap best model and scaler and seq_length in an object
    class WrappedLSTM:
        def __init__(self, model, scaler, seq_length):
            self.model = model
            self.scaler = scaler
            self.seq_length = seq_length

        def predict(self, X):
            X_scaled = self.scaler.transform(X)
            # Dummy padding to handle seq_length issues for single/few predictions, though proper usage requires historical data
            pad_size = self.seq_length - 1
            if len(X_scaled) < self.seq_length:
                # pad with first element
                pad = np.repeat([X_scaled[0]], pad_size, axis=0)
                X_scaled = np.vstack([pad, X_scaled])
            else:
                # For proper test set prediction, we pad the beginning so we get predictions for all rows
                pad = np.repeat([X_scaled[0]], pad_size, axis=0)
                X_scaled = np.vstack([pad, X_scaled])

            X_seq, _ = create_sequences(X_scaled, np.zeros(len(X_scaled)), self.seq_length)

            self.model.eval()
            with torch.no_grad():
                preds = self.model(torch.tensor(X_seq, dtype=torch.float32))
            return preds.numpy().flatten()

    return WrappedLSTM(best_model, best_scaler, best_seq_length)
