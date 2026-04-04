import numpy as np
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import copy
import pandas as pd

def train_svr(X_train, y_train, X_val, y_val):
    """
    Trains SVR with StandardScaler in a pipeline and performs grid search on the validation set.
    """
    best_rmse = float('inf')
    best_model = None

    # Grid search parameters
    C_params = [0.1, 1.0, 10.0]
    gamma_params = ['scale', 'auto', 0.1, 0.01]

    for C in C_params:
        for gamma in gamma_params:
            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('svr', SVR(kernel='rbf', C=C, gamma=gamma))
            ])

            pipeline.fit(X_train, y_train)
            preds = pipeline.predict(X_val)
            rmse = np.sqrt(mean_squared_error(y_val, preds))

            if rmse < best_rmse:
                best_rmse = rmse
                best_model = pipeline

    return best_model, best_rmse

def train_pls(X_train, y_train, X_val, y_val):
    """
    Trains PLS with StandardScaler in a pipeline, testing different number of components.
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
        preds = pipeline.predict(X_val).flatten() # Use flatten as requested
        rmse = np.sqrt(mean_squared_error(y_val, preds))

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = pipeline

    return best_model, best_rmse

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
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length])
    return np.array(xs), np.array(ys)

def train_lstm(X_train, y_train, X_val, y_val):
    """
    Trains PyTorch LSTM with sliding windows and performs grid search.
    """
    best_rmse = float('inf')
    best_model_state = None
    best_params = {}
    best_scaler = None

    # Grid search parameters
    seq_lengths = [3, 5]
    hidden_sizes = [16, 32]
    learning_rates = [0.01, 0.001]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    for seq_length in seq_lengths:
        for hidden_size in hidden_sizes:
            for lr in learning_rates:
                # Scale data
                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                X_val_scaled = scaler.transform(X_val)

                # Create sequences
                X_seq_train, y_seq_train = create_sequences(X_train_scaled, y_train.values if isinstance(y_train, pd.Series) else y_train, seq_length)
                X_seq_val, y_seq_val = create_sequences(X_val_scaled, y_val.values if isinstance(y_val, pd.Series) else y_val, seq_length)

                if len(X_seq_train) == 0 or len(X_seq_val) == 0:
                    continue

                # Convert to tensors
                train_dataset = TensorDataset(torch.tensor(X_seq_train, dtype=torch.float32), torch.tensor(y_seq_train, dtype=torch.float32))
                train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

                model = LSTMModel(input_size=X_train.shape[1], hidden_size=hidden_size).to(device)
                criterion = nn.MSELoss()
                optimizer = torch.optim.Adam(model.parameters(), lr=lr)

                # Train model
                epochs = 50
                model.train()
                for epoch in range(epochs):
                    for batch_X, batch_y in train_loader:
                        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                        optimizer.zero_grad()
                        outputs = model(batch_X)
                        loss = criterion(outputs.view(-1), batch_y.view(-1))
                        loss.backward()
                        optimizer.step()

                # Evaluate on validation set
                model.eval()
                with torch.no_grad():
                    val_X_tensor = torch.tensor(X_seq_val, dtype=torch.float32).to(device)
                    val_y_tensor = torch.tensor(y_seq_val, dtype=torch.float32).to(device)

                    val_outputs = model(val_X_tensor)
                    val_loss = criterion(val_outputs.view(-1), val_y_tensor.view(-1))
                    rmse = torch.sqrt(val_loss).item()

                if rmse < best_rmse:
                    best_rmse = rmse
                    best_model_state = copy.deepcopy(model.state_dict())
                    best_params = {'seq_length': seq_length, 'hidden_size': hidden_size}
                    best_scaler = scaler

    # Reconstruct best model wrapper for easier prediction
    class BestLSTMWrapper:
        def __init__(self, state_dict, params, scaler, input_size):
            self.model = LSTMModel(input_size, params['hidden_size'])
            self.model.load_state_dict(state_dict)
            self.model.eval()
            self.seq_length = params['seq_length']
            self.scaler = scaler

        def predict(self, X):
            X_scaled = self.scaler.transform(X)
            # Create sequences just for predicting the valid ones, padding start if needed
            # For simplicity in output matching, we pad the beginning with the first row
            padded_X = np.vstack([np.tile(X_scaled[0], (self.seq_length, 1)), X_scaled])
            X_seq, _ = create_sequences(padded_X, np.zeros(len(padded_X)), self.seq_length)

            # X_seq will be length len(X) + 1 because we added seq_length rows, wait,
            # len(padded_X) = len(X) + seq_length
            # create_sequences creates len(padded_X) - seq_length = len(X) sequences

            with torch.no_grad():
                X_tensor = torch.tensor(X_seq, dtype=torch.float32)
                preds = self.model(X_tensor).view(-1).numpy()
            return preds

    if best_model_state is not None:
        best_model_wrapper = BestLSTMWrapper(best_model_state, best_params, best_scaler, X_train.shape[1])
        return best_model_wrapper, best_rmse
    else:
        return None, float('inf')
