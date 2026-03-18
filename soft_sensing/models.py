import numpy as np
import torch
import torch.nn as nn
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import PredefinedSplit, GridSearchCV
from sklearn.preprocessing import StandardScaler

from sklearn.pipeline import Pipeline

def train_svr(X_train, y_train, X_val, y_val):
    # Combine train and val sets for GridSearch
    X_combined = np.vstack((X_train, X_val))
    y_combined = np.concatenate((y_train, y_val))

    # Create a PredefinedSplit to use exactly the val set for validation
    test_fold = np.concatenate([-1 * np.ones(len(X_train)), np.zeros(len(X_val))])
    ps = PredefinedSplit(test_fold)

    param_grid = {
        'svr__C': [0.1, 1, 10, 100],
        'svr__gamma': ['scale', 'auto', 0.1, 0.01, 0.001],
        'svr__kernel': ['rbf', 'linear']
    }

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])

    clf = GridSearchCV(pipeline, param_grid, cv=ps, scoring='neg_root_mean_squared_error', n_jobs=-1)

    clf.fit(X_combined, y_combined)
    print(f"Best SVR parameters: {clf.best_params_}")

    return clf.best_estimator_

def train_pls(X_train, y_train, X_val, y_val):
    X_combined = np.vstack((X_train, X_val))
    y_combined = np.concatenate((y_train, y_val))

    test_fold = np.concatenate([-1 * np.ones(len(X_train)), np.zeros(len(X_val))])
    ps = PredefinedSplit(test_fold)

    # Number of components cannot exceed the number of features
    max_components = min(X_train.shape[1], 10)
    param_grid = {
        'pls__n_components': list(range(1, max_components + 1))
    }

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])

    clf = GridSearchCV(pipeline, param_grid, cv=ps, scoring='neg_root_mean_squared_error', n_jobs=-1)

    clf.fit(X_combined, y_combined)
    print(f"Best PLS parameters: {clf.best_params_}")

    return clf.best_estimator_

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out

def _create_sequences(data, target, seq_length):
    xs = []
    ys = []
    for i in range(len(data) - seq_length):
        x = data[i:(i + seq_length)]
        y = target[i + seq_length]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

def train_lstm(X_train, y_train, X_val, y_val, X_test, y_test, seq_length=5):
    # Standardize data
    scaler_x = StandardScaler()
    scaler_y = StandardScaler()

    X_train_scaled = scaler_x.fit_transform(X_train)
    X_val_scaled = scaler_x.transform(X_val)
    X_test_scaled = scaler_x.transform(X_test)

    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
    y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1)).flatten()
    y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).flatten()

    X_train_seq, y_train_seq = _create_sequences(X_train_scaled, y_train_scaled, seq_length)
    X_val_seq, y_val_seq = _create_sequences(X_val_scaled, y_val_scaled, seq_length)
    X_test_seq, y_test_seq = _create_sequences(X_test_scaled, y_test_scaled, seq_length)

    X_train_t = torch.tensor(X_train_seq, dtype=torch.float32)
    y_train_t = torch.tensor(y_train_seq, dtype=torch.float32).unsqueeze(1)
    X_val_t = torch.tensor(X_val_seq, dtype=torch.float32)
    y_val_t = torch.tensor(y_val_seq, dtype=torch.float32).unsqueeze(1)
    X_test_t = torch.tensor(X_test_seq, dtype=torch.float32)
    y_test_t = torch.tensor(y_test_seq, dtype=torch.float32).unsqueeze(1)

    input_size = X_train.shape[1]
    output_size = 1

    # Hyperparameter search space
    hidden_sizes = [32, 64]
    learning_rates = [0.01, 0.001]
    num_epochs = 100
    patience = 10

    best_val_loss = float('inf')
    best_model_state = None
    best_params = {}

    import copy

    for hs in hidden_sizes:
        for lr in learning_rates:
            model = LSTMModel(input_size, hs, 1, output_size)
            criterion = nn.MSELoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)

            # Early stopping variables
            epochs_no_improve = 0
            current_best_val_loss = float('inf')
            current_best_model_state = None

            for epoch in range(num_epochs):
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

                if val_loss < current_best_val_loss:
                    current_best_val_loss = val_loss
                    epochs_no_improve = 0
                    current_best_model_state = copy.deepcopy(model.state_dict())
                else:
                    epochs_no_improve += 1

                if epochs_no_improve == patience:
                    break

            if current_best_val_loss < best_val_loss:
                best_val_loss = current_best_val_loss
                best_model_state = current_best_model_state
                best_params = {'hidden_size': hs, 'lr': lr}

    print(f"Best LSTM parameters: {best_params}")

    # Evaluate best model on test set
    best_model = LSTMModel(input_size, best_params['hidden_size'], 1, output_size)
    best_model.load_state_dict(best_model_state)
    best_model.eval()

    with torch.no_grad():
        test_predictions_scaled = best_model(X_test_t).numpy()

    # Inverse transform
    test_predictions = scaler_y.inverse_transform(test_predictions_scaled).flatten()

    # We return the predictions directly aligned with y_test[seq_length:]
    # and the true values it corresponds to.
    return test_predictions, y_test[seq_length:]
