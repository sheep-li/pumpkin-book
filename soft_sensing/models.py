import numpy as np
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import root_mean_squared_error
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import copy

def train_svr(X_train, y_train, X_val, y_val, X_test, y_test):
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])

    param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__epsilon': [0.01, 0.1, 0.2]
    }

    # We can use GridSearchCV on training data and evaluate on validation,
    # or use PredefinedSplit. Here we use standard CV on train.
    grid = GridSearchCV(pipeline, param_grid, cv=3, scoring='neg_root_mean_squared_error')
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_

    preds = best_model.predict(X_test)
    rmse = root_mean_squared_error(y_test, preds)
    return preds, rmse

def train_pls(X_train, y_train, X_val, y_val, X_test, y_test):
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])

    # PLS max components is min(n_samples, n_features)
    max_comp = min(X_train.shape[0], X_train.shape[1])
    # Usually we don't need more than 10 or 20 components
    max_comp = min(max_comp, 10)

    param_grid = {
        'pls__n_components': range(1, max_comp + 1)
    }

    grid = GridSearchCV(pipeline, param_grid, cv=3, scoring='neg_root_mean_squared_error')
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_

    # PLSRegression predictions can be 2D, so flatten it
    preds = best_model.predict(X_test).flatten()
    rmse = root_mean_squared_error(y_test, preds)
    return preds, rmse

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x is (batch_size, seq_length, input_size)
        out, _ = self.lstm(x)
        # We only want the last time step output
        out = self.fc(out[:, -1, :])
        return out

def create_sequences(X, y, seq_length):
    xs = []
    ys = []
    for i in range(len(X) - seq_length + 1):
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length - 1])
    return np.array(xs), np.array(ys)

def train_lstm(X_train, y_train, X_val, y_val, X_test, y_test):
    # Standardize data manually for LSTM
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # Hyperparameter grid for manual search
    hidden_sizes = [16, 32]
    learning_rates = [0.01, 0.001]
    seq_lengths = [3, 5]

    best_val_loss = float('inf')
    best_model_state = None
    best_params = {}
    best_seq_length = 3

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    for seq_length in seq_lengths:
        # If dataset is smaller than seq_length, skip
        if len(X_train) < seq_length or len(X_val) < seq_length or len(X_test) < seq_length:
            continue

        X_tr_seq, y_tr_seq = create_sequences(X_train_scaled, y_train, seq_length)
        X_va_seq, y_va_seq = create_sequences(X_val_scaled, y_val, seq_length)

        train_dataset = TensorDataset(torch.tensor(X_tr_seq, dtype=torch.float32),
                                      torch.tensor(y_tr_seq, dtype=torch.float32))
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

        X_va_tensor = torch.tensor(X_va_seq, dtype=torch.float32).to(device)
        y_va_tensor = torch.tensor(y_va_seq, dtype=torch.float32).to(device)

        for hidden_size in hidden_sizes:
            for lr in learning_rates:
                model = LSTMModel(input_size=X_train.shape[1], hidden_size=hidden_size).to(device)
                criterion = nn.MSELoss()
                optimizer = torch.optim.Adam(model.parameters(), lr=lr)

                epochs = 50
                patience = 10
                patience_counter = 0
                local_best_val_loss = float('inf')
                local_best_model_state = None

                for epoch in range(epochs):
                    model.train()
                    for batch_x, batch_y in train_loader:
                        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                        optimizer.zero_grad()
                        outputs = model(batch_x)
                        # Flatten outputs and targets to prevent target size mismatch warnings
                        loss = criterion(outputs.view(-1), batch_y.view(-1))
                        loss.backward()
                        optimizer.step()

                    model.eval()
                    with torch.no_grad():
                        val_outputs = model(X_va_tensor)
                        val_loss = criterion(val_outputs.view(-1), y_va_tensor.view(-1)).item()

                    if val_loss < local_best_val_loss:
                        local_best_val_loss = val_loss
                        local_best_model_state = copy.deepcopy(model.state_dict())
                        patience_counter = 0
                    else:
                        patience_counter += 1

                    if patience_counter >= patience:
                        break

                if local_best_val_loss < best_val_loss:
                    best_val_loss = local_best_val_loss
                    best_model_state = local_best_model_state
                    best_params = {'hidden_size': hidden_size, 'lr': lr, 'seq_length': seq_length}
                    best_seq_length = seq_length

    # Use best model to evaluate on test set
    if best_model_state is None:
        raise RuntimeError("LSTM training failed to find a best model.")

    final_model = LSTMModel(input_size=X_train.shape[1], hidden_size=best_params['hidden_size']).to(device)
    final_model.load_state_dict(best_model_state)
    final_model.eval()

    X_te_seq, y_te_seq = create_sequences(X_test_scaled, y_test, best_seq_length)
    X_te_tensor = torch.tensor(X_te_seq, dtype=torch.float32).to(device)

    with torch.no_grad():
        test_outputs = final_model(X_te_tensor).cpu().numpy().flatten()

    # Pad the predictions to match original test length
    # because create_sequences drops first (seq_length - 1) elements
    padding = np.full(best_seq_length - 1, np.nan)
    preds = np.concatenate((padding, test_outputs))

    # Compute RMSE only on the non-NaN predictions
    rmse = root_mean_squared_error(y_test[best_seq_length - 1:], test_outputs)

    return preds, rmse
