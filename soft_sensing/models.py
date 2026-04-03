import numpy as np
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error

def train_svr(X_train, y_train, X_val, y_val):
    """
    Train an SVR model using grid search on the validation set.
    """
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])

    # Define a simple parameter grid for SVR
    param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__epsilon': [0.01, 0.1, 0.2]
    }

    # Since we want to optimize on the validation set, we can use PredefinedSplit
    # or just manually evaluate. Let's manually evaluate to be explicit about using the validation set
    best_score = float('inf')
    best_params = None
    best_model = None

    for C in param_grid['svr__C']:
        for epsilon in param_grid['svr__epsilon']:
            model = Pipeline([
                ('scaler', StandardScaler()),
                ('svr', SVR(C=C, epsilon=epsilon))
            ])
            model.fit(X_train, y_train)
            preds = model.predict(X_val)
            rmse = np.sqrt(mean_squared_error(y_val, preds))

            if rmse < best_score:
                best_score = rmse
                best_params = {'C': C, 'epsilon': epsilon}
                best_model = model

    # Retrain best model on train+val
    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))
    best_model.fit(X_train_val, y_train_val)

    return best_model, best_params

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import copy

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
    Train an LSTM model using grid search on the validation set.
    Requires sequence generation.
    """
    # Grid search parameters
    seq_lengths = [3, 5]
    hidden_sizes = [16, 32]
    learning_rates = [0.01, 0.001]

    best_score = float('inf')
    best_params = None
    best_model_state = None
    best_scaler = None

    epochs = 50
    batch_size = 32

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    for seq_len in seq_lengths:
        # Scale data
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        # Create sequences
        X_seq_train, y_seq_train = create_sequences(X_train_scaled, y_train, seq_len)
        X_seq_val, y_seq_val = create_sequences(X_val_scaled, y_val, seq_len)

        if len(X_seq_train) == 0 or len(X_seq_val) == 0:
            continue

        train_dataset = TensorDataset(torch.tensor(X_seq_train, dtype=torch.float32),
                                      torch.tensor(y_seq_train, dtype=torch.float32))
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)

        X_val_tensor = torch.tensor(X_seq_val, dtype=torch.float32).to(device)
        y_val_tensor = torch.tensor(y_seq_val, dtype=torch.float32).to(device)

        for hidden_size in hidden_sizes:
            for lr in learning_rates:
                model = LSTMModel(input_size=X_train.shape[1], hidden_size=hidden_size).to(device)
                criterion = nn.MSELoss()
                optimizer = torch.optim.Adam(model.parameters(), lr=lr)

                # Early stopping state
                min_val_loss = float('inf')
                best_local_model_state = None
                patience = 5
                patience_counter = 0

                for epoch in range(epochs):
                    model.train()
                    for batch_x, batch_y in train_loader:
                        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                        optimizer.zero_grad()
                        outputs = model(batch_x)
                        loss = criterion(outputs.view(-1), batch_y.view(-1))
                        loss.backward()
                        optimizer.step()

                    # Validation
                    model.eval()
                    with torch.no_grad():
                        val_outputs = model(X_val_tensor)
                        val_loss = criterion(val_outputs.view(-1), y_val_tensor.view(-1)).item()

                    if val_loss < min_val_loss:
                        min_val_loss = val_loss
                        best_local_model_state = copy.deepcopy(model.state_dict())
                        patience_counter = 0
                    else:
                        patience_counter += 1

                    if patience_counter >= patience:
                        break

                val_rmse = np.sqrt(min_val_loss)
                if val_rmse < best_score:
                    best_score = val_rmse
                    best_params = {'seq_length': seq_len, 'hidden_size': hidden_size, 'lr': lr}
                    best_model_state = best_local_model_state
                    best_scaler = scaler

    # Reconstruct the best model
    best_model = LSTMModel(input_size=X_train.shape[1], hidden_size=best_params['hidden_size']).to(device)
    best_model.load_state_dict(best_model_state)

    # We return a wrapper to make prediction simple like sklearn
    class LSTMWrapper:
        def __init__(self, model, scaler, seq_length, device):
            self.model = model
            self.scaler = scaler
            self.seq_length = seq_length
            self.device = device

        def predict(self, X):
            X_scaled = self.scaler.transform(X)
            # Create dummy y to use create_sequences
            dummy_y = np.zeros(len(X_scaled))
            X_seq, _ = create_sequences(X_scaled, dummy_y, self.seq_length)

            if len(X_seq) == 0:
                return np.array([])

            X_tensor = torch.tensor(X_seq, dtype=torch.float32).to(self.device)
            self.model.eval()
            with torch.no_grad():
                preds = self.model(X_tensor).cpu().numpy().flatten()

            # Pad the beginning to match original length
            pad = np.full(self.seq_length, np.nan)
            return np.concatenate((pad, preds))

    wrapper = LSTMWrapper(best_model, best_scaler, best_params['seq_length'], device)
    return wrapper, best_params

def train_pls(X_train, y_train, X_val, y_val):
    """
    Train a PLS model using grid search on the validation set.
    """
    max_comp = min(X_train.shape[1], 10) # limit to 10 or number of features
    param_grid = {'n_components': range(1, max_comp + 1)}

    best_score = float('inf')
    best_params = None
    best_model = None

    for n_comp in param_grid['n_components']:
        model = Pipeline([
            ('scaler', StandardScaler()),
            ('pls', PLSRegression(n_components=n_comp))
        ])
        model.fit(X_train, y_train)
        preds = model.predict(X_val).flatten()
        rmse = np.sqrt(mean_squared_error(y_val, preds))

        if rmse < best_score:
            best_score = rmse
            best_params = {'n_components': n_comp}
            best_model = model

    # Retrain best model on train+val
    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))
    best_model.fit(X_train_val, y_train_val)

    return best_model, best_params
