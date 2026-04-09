import numpy as np
import copy
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.cross_decomposition import PLSRegression
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

class SVRModel:
    def __init__(self):
        self.model = Pipeline([
            ('scaler', StandardScaler()),
            ('svr', SVR())
        ])

        # Define hyperparameter grid for optimization
        self.param_grid = {
            'svr__C': [0.1, 1, 10, 100],
            'svr__epsilon': [0.01, 0.1, 0.5],
            'svr__gamma': ['scale', 'auto', 0.1, 0.01]
        }
        self.best_model = None

    def optimize_and_train(self, X_train, y_train, X_val, y_val):
        """
        Uses GridSearchCV to find best parameters using a custom split
        or pre-defined validation set.
        Since we have a specific time-series split, we can evaluate on val manually,
        or use PredefinedSplit. For simplicity, we just use cross-validation on train
        to find best params, and train on the whole train set.
        """
        # We can just fit using standard CV on training set or implement custom.
        # Standard CV on training is fine for basic hyperparameter tuning if not purely sequential,
        # but for time-series it's better to use TimeSeriesSplit.
        from sklearn.model_selection import TimeSeriesSplit
        tscv = TimeSeriesSplit(n_splits=3)

        grid_search = GridSearchCV(self.model, self.param_grid, cv=tscv, scoring='neg_mean_squared_error', n_jobs=-1)
        grid_search.fit(X_train, y_train)

        self.best_model = grid_search.best_estimator_
        # Finally, we can refit on train+val if we want, or just train
        # Here we just keep the best model trained on X_train
        # For a true validation set evaluation during param search:
        # We could evaluate the best_model on X_val.
        return self.best_model

    def predict(self, X):
        if self.best_model is None:
            raise ValueError("Model is not trained yet.")
        return self.best_model.predict(X)

class PLSModel:
    def __init__(self):
        self.best_model = None

    def optimize_and_train(self, X_train, y_train, X_val, y_val):
        from sklearn.metrics import mean_squared_error

        max_components = min(X_train.shape[1], 10)
        best_n_comp = 1
        best_val_rmse = float('inf')

        # Optimize n_components using validation set
        for n_comp in range(1, max_components + 1):
            model = Pipeline([
                ('scaler', StandardScaler()),
                ('pls', PLSRegression(n_components=n_comp))
            ])
            model.fit(X_train, y_train)

            preds = model.predict(X_val).flatten()
            rmse = np.sqrt(mean_squared_error(y_val, preds))

            if rmse < best_val_rmse:
                best_val_rmse = rmse
                best_n_comp = n_comp
                self.best_model = model

        return self.best_model

    def predict(self, X):
        if self.best_model is None:
            raise ValueError("Model is not trained yet.")
        # Flatten PLS output to avoid 1-dimensional array ValueError
        return self.best_model.predict(X).flatten()

class LSTMPyTorch(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(LSTMPyTorch, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x is (batch, seq_len, input_size)
        out, _ = self.lstm(x)
        out = out[:, -1, :] # Last time step
        out = self.fc(out)
        return out

class LSTMModel:
    def __init__(self):
        self.best_model_state = None
        self.best_params = {}
        self.scaler = StandardScaler()
        self.seq_length = 3

    def create_sequences(self, data, target, seq_length):
        xs, ys = [], []
        for i in range(len(data) - seq_length):
            x = data[i:(i + seq_length)]
            y = target[i + seq_length]
            xs.append(x)
            ys.append(y)
        return np.array(xs), np.array(ys)

    def optimize_and_train(self, X_train, y_train, X_val, y_val):
        from sklearn.metrics import mean_squared_error

        # Grid search manually
        hidden_sizes = [16, 32]
        learning_rates = [0.01, 0.001]
        seq_lengths = [3, 5]

        best_val_loss = float('inf')

        # Fit scaler on X_train only to avoid data leakage
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)

        for seq_length in seq_lengths:
            for hidden_size in hidden_sizes:
                for lr in learning_rates:
                    # Create sequences
                    X_train_seq, y_train_seq = self.create_sequences(X_train_scaled, y_train, seq_length)
                    X_val_seq, y_val_seq = self.create_sequences(X_val_scaled, y_val, seq_length)

                    if len(X_train_seq) == 0 or len(X_val_seq) == 0:
                        continue

                    train_dataset = TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32),
                                                  torch.tensor(y_train_seq, dtype=torch.float32))
                    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)

                    model = LSTMPyTorch(X_train.shape[1], hidden_size)
                    criterion = nn.MSELoss()
                    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

                    epochs = 20
                    for epoch in range(epochs):
                        model.train()
                        for inputs, targets in train_loader:
                            optimizer.zero_grad()
                            outputs = model(inputs)
                            # use .view(-1) to flatten
                            loss = criterion(outputs.view(-1), targets.view(-1))
                            loss.backward()
                            optimizer.step()

                    # Evaluate on validation
                    model.eval()
                    with torch.no_grad():
                        val_inputs = torch.tensor(X_val_seq, dtype=torch.float32)
                        val_targets = torch.tensor(y_val_seq, dtype=torch.float32)
                        val_outputs = model(val_inputs)
                        val_loss = criterion(val_outputs.view(-1), val_targets.view(-1)).item()

                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        self.best_params = {'hidden_size': hidden_size, 'lr': lr, 'seq_length': seq_length}
                        self.best_model_state = copy.deepcopy(model.state_dict())
                        self.seq_length = seq_length

        # Ensure we have a valid model
        if self.best_model_state is None:
            raise RuntimeError("LSTM optimization failed.")

        # Initialize best model for predictions
        self.model = LSTMPyTorch(X_train.shape[1], self.best_params['hidden_size'])
        self.model.load_state_dict(self.best_model_state)
        self.model.eval()

        return self

    def predict(self, X):
        if self.best_model_state is None:
            raise ValueError("Model is not trained yet.")

        # Pad initial steps by repeating the first row so output matches length
        X_scaled = self.scaler.transform(X)
        padded_X = np.vstack([np.repeat(X_scaled[0:1], self.seq_length, axis=0), X_scaled])

        # Create sequences (dummy targets)
        X_seq, _ = self.create_sequences(padded_X, np.zeros(len(padded_X)), self.seq_length)

        self.model.eval()
        with torch.no_grad():
            inputs = torch.tensor(X_seq, dtype=torch.float32)
            outputs = self.model(inputs)

        # Return flattened array
        return outputs.view(-1).numpy()
