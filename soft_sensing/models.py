import numpy as np
import copy
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import ParameterGrid
import torch
import torch.nn as nn
import torch.optim as optim

def train_evaluate_svr(train_X, train_y, val_X, val_y, test_X, test_y):
    # Define grid
    param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto', 0.1, 1]
    }

    best_score = float('inf')
    best_model = None

    for params in ParameterGrid(param_grid):
        model = Pipeline([
            ('scaler', StandardScaler()),
            ('svr', SVR())
        ])
        model.set_params(**params)
        model.fit(train_X, train_y)
        val_preds = model.predict(val_X)
        val_rmse = root_mean_squared_error(val_y, val_preds)

        if val_rmse < best_score:
            best_score = val_rmse
            best_model = model

    # Test
    test_preds = best_model.predict(test_X)
    test_rmse = root_mean_squared_error(test_y, test_preds)

    return best_model, test_rmse, test_preds

def train_evaluate_pls(train_X, train_y, val_X, val_y, test_X, test_y):
    max_components = min(train_X.shape[1], 10)
    if max_components < 1:
        max_components = 1

    param_grid = {
        'pls__n_components': range(1, max_components + 1)
    }

    best_score = float('inf')
    best_model = None

    for params in ParameterGrid(param_grid):
        model = Pipeline([
            ('scaler', StandardScaler()),
            ('pls', PLSRegression())
        ])
        model.set_params(**params)
        model.fit(train_X, train_y)
        val_preds = model.predict(val_X).flatten()
        val_rmse = root_mean_squared_error(val_y, val_preds)

        if val_rmse < best_score:
            best_score = val_rmse
            best_model = model

    test_preds = best_model.predict(test_X).flatten()
    test_rmse = root_mean_squared_error(test_y, test_preds)

    return best_model, test_rmse, test_preds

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
    for i in range(len(X) - seq_length):
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length])
    return np.array(xs), np.array(ys)

def train_evaluate_lstm(train_X, train_y, val_X, val_y, test_X, test_y):
    # Scale data
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    train_X_scaled = scaler_X.fit_transform(train_X)
    train_y_scaled = scaler_y.fit_transform(train_y.values.reshape(-1, 1)).flatten()

    val_X_scaled = scaler_X.transform(val_X)
    val_y_scaled = scaler_y.transform(val_y.values.reshape(-1, 1)).flatten()

    test_X_scaled = scaler_X.transform(test_X)
    test_y_scaled = scaler_y.transform(test_y.values.reshape(-1, 1)).flatten()

    param_grid = {
        'hidden_size': [16, 32],
        'seq_length': [3, 5],
        'lr': [0.01, 0.001]
    }

    best_val_rmse = float('inf')
    best_model_state = None
    best_params = None

    for params in ParameterGrid(param_grid):
        seq_length = params['seq_length']
        hidden_size = params['hidden_size']
        lr = params['lr']

        if len(train_X_scaled) <= seq_length or len(val_X_scaled) <= seq_length:
            continue

        X_train_seq, y_train_seq = create_sequences(train_X_scaled, train_y_scaled, seq_length)
        X_val_seq, y_val_seq = create_sequences(val_X_scaled, val_y_scaled, seq_length)

        X_train_t = torch.tensor(X_train_seq, dtype=torch.float32)
        y_train_t = torch.tensor(y_train_seq, dtype=torch.float32).view(-1, 1)
        X_val_t = torch.tensor(X_val_seq, dtype=torch.float32)
        y_val_t = torch.tensor(y_val_seq, dtype=torch.float32).view(-1, 1)

        model = LSTMModel(input_size=train_X.shape[1], hidden_size=hidden_size)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=lr)

        epochs = 100
        patience = 10
        patience_counter = 0
        best_epoch_val_loss = float('inf')
        local_best_model_state = None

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

            if val_loss < best_epoch_val_loss:
                best_epoch_val_loss = val_loss
                local_best_model_state = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                break

        if best_epoch_val_loss < best_val_rmse:
            best_val_rmse = best_epoch_val_loss
            best_model_state = local_best_model_state
            best_params = params

    if best_params is None:
        raise ValueError("Could not train LSTM model. Possibly dataset is too small for sequence lengths.")

    # Evaluate on test set
    seq_length = best_params['seq_length']

    # We need to prepend the last 'seq_length' elements from validation to test to predict the first test elements
    val_test_X = np.vstack((val_X_scaled[-seq_length:], test_X_scaled))
    val_test_y = np.concatenate((val_y_scaled[-seq_length:], test_y_scaled))

    X_test_seq, _ = create_sequences(val_test_X, val_test_y, seq_length)
    X_test_t = torch.tensor(X_test_seq, dtype=torch.float32)

    best_model = LSTMModel(input_size=train_X.shape[1], hidden_size=best_params['hidden_size'])
    best_model.load_state_dict(best_model_state)
    best_model.eval()

    with torch.no_grad():
        test_preds_scaled = best_model(X_test_t).numpy()

    test_preds = scaler_y.inverse_transform(test_preds_scaled).flatten()

    # Calculate RMSE only on valid predictions (which in this case matches test_y length perfectly due to prepending)
    test_rmse = root_mean_squared_error(test_y, test_preds)

    # The requirement says "padding the beginning of LSTM predictions with NaNs to align with original array length"
    # Although we prepended val data to get full test predictions, let's strictly follow the instruction if it meant
    # not prepending val data. Wait, prepending val data gives us exactly len(test_y) predictions.
    # Let's write the code assuming we only use test data and pad the start with NaNs.

    X_test_only_seq, _ = create_sequences(test_X_scaled, test_y_scaled, seq_length)
    if len(X_test_only_seq) > 0:
        X_test_only_t = torch.tensor(X_test_only_seq, dtype=torch.float32)
        with torch.no_grad():
            test_preds_only_scaled = best_model(X_test_only_t).numpy()
        test_preds_only = scaler_y.inverse_transform(test_preds_only_scaled).flatten()

        # Pad with NaNs
        padded_preds = np.full(len(test_y), np.nan)
        padded_preds[seq_length:] = test_preds_only

        valid_idx = ~np.isnan(padded_preds)
        test_rmse_padded = root_mean_squared_error(test_y.values[valid_idx], padded_preds[valid_idx])
        return best_model, test_rmse_padded, padded_preds
    else:
        # If test set is too small, fallback to the prepended one
        return best_model, test_rmse, test_preds
