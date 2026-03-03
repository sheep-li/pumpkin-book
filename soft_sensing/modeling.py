import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

def select_features(df, target_col, threshold=0.1):
    """
    Selects features based on absolute Pearson correlation with the target variable.
    Ignores non-numeric columns.
    """
    numeric_df = df.select_dtypes(include=[np.number])
    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column '{target_col}' not found or not numeric.")

    correlations = numeric_df.corr()[target_col].abs()

    # Drop target column from correlation series
    correlations = correlations.drop(target_col)

    # Select features above threshold
    selected_features = correlations[correlations >= threshold].index.tolist()
    print(f"Selected {len(selected_features)} features with abs correlation >= {threshold}")

    return selected_features

def split_data_sequential(X, y, train_ratio=0.7, val_ratio=0.15):
    """
    Splits data sequentially without shuffling to maintain time-series nature.
    """
    n = len(X)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    return X_train, y_train, X_val, y_val, X_test, y_test

def optimize_svr(X_train, y_train, X_val, y_val):
    """
    Hyperparameter optimization for SVR.
    """
    print("Optimizing SVR...")
    # SVR doesn't naturally take a separate val set for GridSearchCV, so we can combine train+val or just use train with CV
    # Since we must use sequential split and SVR's GridSearchCV uses CV, we use PredefinedSplit or just train on train+val
    from sklearn.model_selection import PredefinedSplit

    X_combined = np.vstack((X_train, X_val))
    y_combined = np.concatenate((y_train, y_val))

    # -1 for train, 0 for validation
    test_fold = np.concatenate([-np.ones(len(X_train)), np.zeros(len(X_val))])
    ps = PredefinedSplit(test_fold)

    param_grid = {
        'C': [0.1, 1, 10, 100],
        'gamma': ['scale', 'auto', 0.1, 0.01],
        'kernel': ['rbf']
    }

    svr = SVR()
    grid_search = GridSearchCV(svr, param_grid, cv=ps, scoring='neg_root_mean_squared_error', n_jobs=-1)
    grid_search.fit(X_combined, y_combined)

    print(f"Best SVR params: {grid_search.best_params_}")
    return grid_search.best_estimator_

def optimize_pls(X_train, y_train, X_val, y_val):
    """
    Hyperparameter optimization for PLS.
    """
    print("Optimizing PLS...")
    best_n_components = 1
    best_rmse = float('inf')
    best_model = None

    max_components = min(X_train.shape[1], 15)

    for n_components in range(1, max_components + 1):
        pls = PLSRegression(n_components=n_components)
        pls.fit(X_train, y_train)

        y_val_pred = pls.predict(X_val).flatten()
        rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))

        if rmse < best_rmse:
            best_rmse = rmse
            best_n_components = n_components
            best_model = pls

    print(f"Best PLS params: {{'n_components': {best_n_components}}}")
    return best_model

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

def optimize_lstm(X_train, y_train, X_val, y_val, seq_length=5, epochs=50, batch_size=32):
    """
    Hyperparameter optimization (and training) for PyTorch LSTM.
    We'll do a simple search over hidden_size and num_layers.
    """
    print("Optimizing LSTM...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create sequences
    X_train_seq, y_train_seq = create_sequences(X_train, y_train, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val, y_val, seq_length)

    if len(X_train_seq) == 0 or len(X_val_seq) == 0:
        print("Dataset too small for given sequence length. Returning a basic model.")
        return None, seq_length

    # Convert to tensors
    X_train_t = torch.tensor(X_train_seq, dtype=torch.float32).to(device)
    y_train_t = torch.tensor(y_train_seq, dtype=torch.float32).view(-1, 1).to(device)
    X_val_t = torch.tensor(X_val_seq, dtype=torch.float32).to(device)
    y_val_t = torch.tensor(y_val_seq, dtype=torch.float32).view(-1, 1).to(device)

    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)

    input_size = X_train_t.shape[2]

    param_grid = {
        'hidden_size': [16, 32],
        'num_layers': [1, 2],
        'lr': [0.01, 0.001]
    }

    best_loss = float('inf')
    best_model_state = None
    best_params = {}

    criterion = nn.MSELoss()

    import copy

    for hs in param_grid['hidden_size']:
        for nl in param_grid['num_layers']:
            for lr in param_grid['lr']:
                model = LSTMModel(input_size, hs, nl).to(device)
                optimizer = torch.optim.Adam(model.parameters(), lr=lr)

                # Training loop
                for epoch in range(epochs):
                    model.train()
                    for batch_X, batch_y in train_loader:
                        optimizer.zero_grad()
                        outputs = model(batch_X)
                        loss = criterion(outputs, batch_y)
                        loss.backward()
                        optimizer.step()

                # Validation
                model.eval()
                with torch.no_grad():
                    val_outputs = model(X_val_t)
                    val_loss = criterion(val_outputs, y_val_t).item()

                if val_loss < best_loss:
                    best_loss = val_loss
                    best_params = {'hidden_size': hs, 'num_layers': nl, 'lr': lr}
                    best_model_state = copy.deepcopy(model.state_dict())

    print(f"Best LSTM params: {best_params}")

    # Load best model
    best_model = LSTMModel(input_size, best_params['hidden_size'], best_params['num_layers']).to(device)
    best_model.load_state_dict(best_model_state)
    best_model.eval()

    return best_model, seq_length

def evaluate_lstm(model, X_test, y_test, seq_length):
    device = next(model.parameters()).device
    X_test_seq, y_test_seq = create_sequences(X_test, y_test, seq_length)
    if len(X_test_seq) == 0:
        return np.array([]), np.array([])

    X_test_t = torch.tensor(X_test_seq, dtype=torch.float32).to(device)
    model.eval()
    with torch.no_grad():
        preds = model(X_test_t).cpu().numpy().flatten()

    return preds, y_test_seq
