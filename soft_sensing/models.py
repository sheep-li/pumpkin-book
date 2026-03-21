import copy
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import root_mean_squared_error
from typing import Tuple
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

def train_svr(X_train: pd.DataFrame, y_train: pd.Series, X_val: pd.DataFrame, y_val: pd.Series) -> Tuple[Pipeline, float]:
    """Trains an SVR model and tunes hyperparameters on validation set."""
    best_rmse = float('inf')
    best_model = None

    C_values = [0.1, 1, 10]
    epsilon_values = [0.01, 0.1, 0.2]

    for C in C_values:
        for epsilon in epsilon_values:
            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('svr', SVR(C=C, epsilon=epsilon))
            ])
            pipeline.fit(X_train, y_train)
            preds = pipeline.predict(X_val)
            rmse = root_mean_squared_error(y_val, preds)

            if rmse < best_rmse:
                best_rmse = rmse
                best_model = pipeline

    return best_model, best_rmse

def train_pls(X_train: pd.DataFrame, y_train: pd.Series, X_val: pd.DataFrame, y_val: pd.Series) -> Tuple[Pipeline, float]:
    """Trains a PLS model and tunes hyperparameters on validation set."""
    best_rmse = float('inf')
    best_model = None

    max_components = min(X_train.shape[1], 10)
    components_values = range(1, max_components + 1)

    for n_components in components_values:
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('pls', PLSRegression(n_components=n_components))
        ])
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_val)
        rmse = root_mean_squared_error(y_val, preds)

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = pipeline

    return best_model, best_rmse

class LSTMModel(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 2):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def train_lstm(X_train: pd.DataFrame, y_train: pd.Series, X_val: pd.DataFrame, y_val: pd.Series, epochs: int = 100, batch_size: int = 32, patience: int = 10) -> Tuple[nn.Module, float, StandardScaler]:
    """Trains an LSTM model using PyTorch and tunes hyperparameters with early stopping."""
    # Standardize inputs
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # Reshape for LSTM: (batch, seq_len, features). We use seq_len=1 for simple sequence formulation
    X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32).unsqueeze(1)
    y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1)

    X_val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32).unsqueeze(1)
    y_val_tensor = torch.tensor(y_val.values, dtype=torch.float32).unsqueeze(1)

    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)

    best_val_rmse = float('inf')
    best_model_state = None
    epochs_no_improve = 0

    model = LSTMModel(input_size=X_train.shape[1])
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    for epoch in range(epochs):
        model.train()
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

        # Validation
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_tensor)
            val_loss = criterion(val_outputs, y_val_tensor)
            val_rmse = np.sqrt(val_loss.item())

            if val_rmse < best_val_rmse:
                best_val_rmse = val_rmse
                best_model_state = copy.deepcopy(model.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

        if epochs_no_improve >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

    # Load best model
    model.load_state_dict(best_model_state)

    return model, best_val_rmse, scaler

def predict_lstm(model: nn.Module, scaler: StandardScaler, X_test: pd.DataFrame) -> np.ndarray:
    """Predicts using the trained LSTM model."""
    X_test_scaled = scaler.transform(X_test)
    X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32).unsqueeze(1)

    model.eval()
    with torch.no_grad():
        preds = model(X_test_tensor)

    return preds.numpy().flatten()
