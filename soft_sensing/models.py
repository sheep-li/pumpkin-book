import pandas as pd
import numpy as np

def select_features(train_df, target_col, threshold=0.1):
    """
    Selects numeric features based on Pearson correlation with the target column.
    Must be executed on the training set to prevent data leakage.
    Returns a list of selected feature column names.
    """
    numeric_df = train_df.select_dtypes(include=[np.number])
    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column '{target_col}' is not numeric or not in dataframe.")

    correlations = numeric_df.corr()[target_col].abs()

    # Select features with correlation > threshold, excluding the target column itself
    selected_features = correlations[(correlations > threshold) & (correlations.index != target_col)].index.tolist()

    return selected_features

import copy
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.metrics import root_mean_squared_error

def _create_predefined_split(X_train, X_val):
    """
    Helper function to create a predefined split for GridSearchCV using explicit train/val sets.
    """
    X_combined = pd.concat([X_train, X_val])
    test_fold = np.concatenate([
        np.full(len(X_train), -1), # -1 indicates training set
        np.full(len(X_val), 0)     # 0 indicates validation set
    ])
    return PredefinedSplit(test_fold), X_combined

def train_svr(X_train, y_train, X_val, y_val):
    """
    Trains an SVR model with StandardScaler and Hyperparameter Optimization via Grid Search.
    """
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])

    param_grid = {
        'svr__C': [0.1, 1.0, 10.0],
        'svr__gamma': ['scale', 'auto', 0.01, 0.1],
        'svr__kernel': ['rbf', 'linear']
    }

    ps, X_combined = _create_predefined_split(X_train, X_val)
    y_combined = pd.concat([y_train, y_val])

    # We use neg_root_mean_squared_error for grid search scoring
    grid_search = GridSearchCV(pipeline, param_grid, cv=ps, scoring='neg_root_mean_squared_error', n_jobs=-1)
    grid_search.fit(X_combined, y_combined)

    return grid_search.best_estimator_

def train_pls(X_train, y_train, X_val, y_val):
    """
    Trains a PLS model with StandardScaler and Hyperparameter Optimization via Grid Search.
    """
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])

    max_components = min(10, X_train.shape[1])
    n_components = list(range(1, max_components + 1)) if max_components > 0 else [1]

    param_grid = {
        'pls__n_components': n_components
    }

    ps, X_combined = _create_predefined_split(X_train, X_val)
    y_combined = pd.concat([y_train, y_val])

    grid_search = GridSearchCV(pipeline, param_grid, cv=ps, scoring='neg_root_mean_squared_error', n_jobs=-1)
    grid_search.fit(X_combined, y_combined)

    return grid_search.best_estimator_

def predict_pls(model, X):
    """
    Predicts using PLS and flattens the output to 1D to prevent pandas assignment errors.
    """
    return model.predict(X).flatten()

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

class LSTMPredictor(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(LSTMPredictor, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.linear = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x is expected to be [batch, seq_len, features]
        out, _ = self.lstm(x)
        # We take the output of the last sequence step
        out = self.linear(out[:, -1, :])
        return out

def create_sliding_windows(X, y, seq_length):
    """
    Creates sliding windows for LSTM.
    X: pandas DataFrame or numpy array
    y: pandas Series or numpy array
    """
    X_arr = X.values if isinstance(X, pd.DataFrame) else X
    y_arr = y.values if isinstance(y, pd.Series) else y

    xs, ys = [], []
    for i in range(len(X_arr) - seq_length):
        xs.append(X_arr[i:(i + seq_length)])
        ys.append(y_arr[i + seq_length])

    return np.array(xs), np.array(ys)

class LSTMModelWrapper:
    def __init__(self, seq_length, hidden_size, lr, epochs=100, patience=10):
        self.seq_length = seq_length
        self.hidden_size = hidden_size
        self.lr = lr
        self.epochs = epochs
        self.patience = patience
        self.model = None
        self.scaler = StandardScaler()

    def fit(self, X_train, y_train, X_val, y_val):
        # Standardize features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)

        # Create sliding windows
        X_train_seq, y_train_seq = create_sliding_windows(X_train_scaled, y_train, self.seq_length)
        X_val_seq, y_val_seq = create_sliding_windows(X_val_scaled, y_val, self.seq_length)

        if len(X_train_seq) == 0 or len(X_val_seq) == 0:
            raise ValueError(f"Sequence length {self.seq_length} is too large for the provided data length.")

        # Convert to PyTorch tensors
        train_x_tensor = torch.tensor(X_train_seq, dtype=torch.float32)
        train_y_tensor = torch.tensor(y_train_seq, dtype=torch.float32)
        val_x_tensor = torch.tensor(X_val_seq, dtype=torch.float32)
        val_y_tensor = torch.tensor(y_val_seq, dtype=torch.float32)

        train_dataset = TensorDataset(train_x_tensor, train_y_tensor)
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

        self.model = LSTMPredictor(input_size=X_train.shape[1], hidden_size=self.hidden_size)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        best_val_loss = float('inf')
        best_model_state = None
        patience_counter = 0

        for epoch in range(self.epochs):
            self.model.train()
            for batch_x, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = self.model(batch_x)
                # Apply .view(-1) to flatten both outputs and targets
                loss = criterion(outputs.view(-1), batch_y.view(-1))
                loss.backward()
                optimizer.step()

            # Validation
            self.model.eval()
            with torch.no_grad():
                val_outputs = self.model(val_x_tensor)
                val_loss = criterion(val_outputs.view(-1), val_y_tensor.view(-1)).item()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = copy.deepcopy(self.model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= self.patience:
                break

        # Load the best model
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)

        return best_val_loss

    def predict(self, X):
        if self.model is None:
            raise RuntimeError("Model is not fitted yet.")

        # Standardize features
        X_scaled = self.scaler.transform(X)

        # We need to pad the beginning with the first element to keep the same size as input X
        # or we return predictions only for the valid sequences. The prompt doesn't specify,
        # but to align predictions with the original X dataframe rows, we pad with the first element.
        pad_size = self.seq_length
        if len(X_scaled) > 0:
            pad = np.repeat([X_scaled[0]], pad_size, axis=0)
            X_padded = np.vstack([pad, X_scaled])
        else:
            return np.array([])

        X_seq, _ = create_sliding_windows(X_padded, np.zeros(len(X_padded)), self.seq_length)
        X_seq = X_seq[:len(X)] # ensure exact length

        x_tensor = torch.tensor(X_seq, dtype=torch.float32)

        self.model.eval()
        with torch.no_grad():
            outputs = self.model(x_tensor)

        return outputs.view(-1).numpy()

def train_lstm(X_train, y_train, X_val, y_val):
    """
    Trains LSTM models with different hyperparameters and selects the best one based on validation loss.
    """
    param_grid = {
        'seq_length': [3, 5],
        'hidden_size': [16, 32],
        'lr': [0.01, 0.001]
    }

    best_loss = float('inf')
    best_model = None

    for seq_length in param_grid['seq_length']:
        for hidden_size in param_grid['hidden_size']:
            for lr in param_grid['lr']:
                try:
                    wrapper = LSTMModelWrapper(seq_length, hidden_size, lr)
                    val_loss = wrapper.fit(X_train, y_train, X_val, y_val)
                    if val_loss < best_loss:
                        best_loss = val_loss
                        best_model = wrapper
                except Exception as e:
                    # Ignore hyperparams that fail (e.g. sequence length > data length)
                    print(f"Skipping seq_length={seq_length}, hidden_size={hidden_size}, lr={lr} due to {e}")

    if best_model is None:
        raise RuntimeError("No LSTM model could be trained. Check your data and hyperparameter grid.")

    return best_model
