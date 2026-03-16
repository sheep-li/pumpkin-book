import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import root_mean_squared_error
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler

class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers=1, dropout=0.0):
        super(LSTMModel, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        # x is (batch, seq_len, input_dim)
        # Initialize hidden state with zeros
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        # We just want the last time step's output
        out = self.fc(out[:, -1, :])
        return out

class LSTMWrapper:
    def __init__(self, hidden_dim=32, num_layers=1, lr=0.01, epochs=100, seq_len=1, dropout=0.0):
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.lr = lr
        self.epochs = epochs
        self.seq_len = seq_len
        self.dropout = dropout if num_layers > 1 else 0.0
        self.model = None
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def _create_sequences(self, X, y=None):
        seqs_X = []
        seqs_y = []
        # If seq_len is 1, it's just normal regression
        for i in range(len(X) - self.seq_len + 1):
            seqs_X.append(X[i:i+self.seq_len])
            if y is not None:
                seqs_y.append(y[i+self.seq_len-1])
        if y is not None:
            return np.array(seqs_X), np.array(seqs_y)
        return np.array(seqs_X)

    def fit(self, X, y, X_val=None, y_val=None):
        X_scaled = self.scaler_X.fit_transform(X)
        y_scaled = self.scaler_y.fit_transform(y.reshape(-1, 1)).flatten()

        X_seq, y_seq = self._create_sequences(X_scaled, y_scaled)

        X_tensor = torch.FloatTensor(X_seq).to(self.device)
        y_tensor = torch.FloatTensor(y_seq).unsqueeze(1).to(self.device)

        input_dim = X.shape[1]
        self.model = LSTMModel(input_dim, self.hidden_dim, self.num_layers, self.dropout).to(self.device)

        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)

        self.model.train()
        for epoch in range(self.epochs):
            optimizer.zero_grad()
            outputs = self.model(X_tensor)
            loss = criterion(outputs, y_tensor)
            loss.backward()
            optimizer.step()

        return self

    def predict(self, X):
        self.model.eval()
        X_scaled = self.scaler_X.transform(X)

        # Pad with the first element if sequence is too short, or use overlapping sequences
        # For simple inference, we create sequences. The first seq_len-1 elements need special handling
        # Here we just pad the beginning to make predictions for every element
        pad_size = self.seq_len - 1
        if pad_size > 0:
            padded_X = np.vstack([np.repeat([X_scaled[0]], pad_size, axis=0), X_scaled])
        else:
            padded_X = X_scaled

        X_seq = self._create_sequences(padded_X)
        X_tensor = torch.FloatTensor(X_seq).to(self.device)

        with torch.no_grad():
            outputs = self.model(X_tensor).cpu().numpy()

        return self.scaler_y.inverse_transform(outputs).flatten()

class SVRWrapper:
    def __init__(self, C=1.0, epsilon=0.1, kernel='rbf'):
        self.model = SVR(C=C, epsilon=epsilon, kernel=kernel)
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()

    def fit(self, X, y):
        X_scaled = self.scaler_X.fit_transform(X)
        y_scaled = self.scaler_y.fit_transform(y.reshape(-1, 1)).flatten()
        self.model.fit(X_scaled, y_scaled)
        return self

    def predict(self, X):
        X_scaled = self.scaler_X.transform(X)
        preds_scaled = self.model.predict(X_scaled)
        return self.scaler_y.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()

class PLSWrapper:
    def __init__(self, n_components=2):
        self.n_components = n_components
        self.model = None
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()

    def fit(self, X, y):
        # PLS needs n_components to be <= number of features and <= number of samples
        n_comps = min(self.n_components, X.shape[1], X.shape[0])
        self.model = PLSRegression(n_components=n_comps)

        X_scaled = self.scaler_X.fit_transform(X)
        y_scaled = self.scaler_y.fit_transform(y.reshape(-1, 1)).flatten()
        self.model.fit(X_scaled, y_scaled)
        return self

    def predict(self, X):
        X_scaled = self.scaler_X.transform(X)
        preds_scaled = self.model.predict(X_scaled).flatten()
        return self.scaler_y.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()

def evaluate_model(model, X, y):
    preds = model.predict(X)
    rmse = root_mean_squared_error(y, preds)
    return preds, rmse

def optimize_lstm(X_train, y_train, X_val, y_val):
    print("Optimizing LSTM...")
    best_rmse = float('inf')
    best_model = None
    best_params = {}

    # Grid search over a small space for demonstration
    hidden_dims = [16, 32]
    lrs = [0.01, 0.001]
    seq_lens = [3, 5]

    for hd in hidden_dims:
        for lr in lrs:
            for sl in seq_lens:
                # Need at least seq_len samples
                if len(X_train) < sl or len(X_val) < sl:
                    continue

                model = LSTMWrapper(hidden_dim=hd, lr=lr, seq_len=sl, epochs=50)
                model.fit(X_train, y_train)
                _, rmse = evaluate_model(model, X_val, y_val)

                if rmse < best_rmse:
                    best_rmse = rmse
                    best_model = model
                    best_params = {'hidden_dim': hd, 'lr': lr, 'seq_len': sl}

    print(f"Best LSTM params: {best_params}, Val RMSE: {best_rmse:.4f}")
    return best_model

def optimize_svr(X_train, y_train, X_val, y_val):
    print("Optimizing SVR...")
    best_rmse = float('inf')
    best_model = None
    best_params = {}

    Cs = [0.1, 1.0, 10.0]
    epsilons = [0.01, 0.1, 0.5]

    for C in Cs:
        for eps in epsilons:
            model = SVRWrapper(C=C, epsilon=eps)
            model.fit(X_train, y_train)
            _, rmse = evaluate_model(model, X_val, y_val)

            if rmse < best_rmse:
                best_rmse = rmse
                best_model = model
                best_params = {'C': C, 'epsilon': eps}

    print(f"Best SVR params: {best_params}, Val RMSE: {best_rmse:.4f}")
    return best_model

def optimize_pls(X_train, y_train, X_val, y_val):
    print("Optimizing PLS...")
    best_rmse = float('inf')
    best_model = None
    best_params = {}

    # Try up to max features or 10, whichever is smaller
    max_comps = min(X_train.shape[1], X_train.shape[0], 10)
    # PLS requires n_components >= 1
    max_comps = max(1, max_comps)

    components = list(range(1, max_comps + 1))

    for n_comp in components:
        model = PLSWrapper(n_components=n_comp)
        model.fit(X_train, y_train)
        _, rmse = evaluate_model(model, X_val, y_val)

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model
            best_params = {'n_components': n_comp}

    print(f"Best PLS params: {best_params}, Val RMSE: {best_rmse:.4f}")
    return best_model
