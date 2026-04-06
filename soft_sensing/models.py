import numpy as np
import copy
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

def evaluate_rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

def train_svr(X_train, y_train, X_val, y_val, X_test, y_test):
    best_rmse = float('inf')
    best_model = None

    C_values = [0.1, 1, 10, 100]
    gamma_values = ['scale', 'auto', 0.1, 0.01]

    for C in C_values:
        for gamma in gamma_values:
            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('svr', SVR(C=C, gamma=gamma))
            ])
            pipeline.fit(X_train, y_train)
            val_preds = pipeline.predict(X_val)
            rmse = evaluate_rmse(y_val, val_preds)

            if rmse < best_rmse:
                best_rmse = rmse
                best_model = pipeline

    test_preds = best_model.predict(X_test)
    test_rmse = evaluate_rmse(y_test, test_preds)

    return test_preds, test_rmse, best_model

def train_pls(X_train, y_train, X_val, y_val, X_test, y_test):
    best_rmse = float('inf')
    best_model = None

    # Don't use more components than features
    max_components = min(10, X_train.shape[1])
    n_components_values = range(1, max_components + 1)

    for n_comp in n_components_values:
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('pls', PLSRegression(n_components=n_comp))
        ])
        pipeline.fit(X_train, y_train)
        val_preds = pipeline.predict(X_val).flatten()
        rmse = evaluate_rmse(y_val, val_preds)

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = pipeline

    test_preds = best_model.predict(X_test).flatten()
    test_rmse = evaluate_rmse(y_test, test_preds)

    return test_preds, test_rmse, best_model

# PyTorch LSTM Model definition
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def create_sequences(data_x, data_y, seq_length):
    xs = []
    ys = []
    for i in range(len(data_x) - seq_length):
        xs.append(data_x[i:(i + seq_length)])
        ys.append(data_y[i + seq_length])
    return np.array(xs), np.array(ys)

def train_lstm(X_train, y_train, X_val, y_val, X_test, y_test):
    # For LSTM, standard scaling is beneficial
    scaler_x = StandardScaler()
    X_train_scaled = scaler_x.fit_transform(X_train)
    X_val_scaled = scaler_x.transform(X_val)
    X_test_scaled = scaler_x.transform(X_test)

    best_rmse = float('inf')
    best_preds = None
    best_model_state = None

    hidden_sizes = [16, 32]
    learning_rates = [0.01, 0.001]
    seq_lengths = [3, 5]

    for seq_length in seq_lengths:
        # We need to skip if the sequence length is longer than the data we have
        if len(X_train_scaled) <= seq_length or len(X_val_scaled) <= seq_length or len(X_test_scaled) <= seq_length:
            continue

        X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train, seq_length)
        X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val, seq_length)
        X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test, seq_length)

        train_dataset = TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32),
                                      torch.tensor(y_train_seq, dtype=torch.float32))
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)

        X_val_tensor = torch.tensor(X_val_seq, dtype=torch.float32)
        y_val_tensor = torch.tensor(y_val_seq, dtype=torch.float32)
        X_test_tensor = torch.tensor(X_test_seq, dtype=torch.float32)

        for hidden_size in hidden_sizes:
            for lr in learning_rates:
                model = LSTMModel(input_size=X_train.shape[1], hidden_size=hidden_size)
                criterion = nn.MSELoss()
                optimizer = torch.optim.Adam(model.parameters(), lr=lr)

                epochs = 50
                for epoch in range(epochs):
                    model.train()
                    for batch_x, batch_y in train_loader:
                        optimizer.zero_grad()
                        outputs = model(batch_x)
                        loss = criterion(outputs.view(-1), batch_y.view(-1))
                        loss.backward()
                        optimizer.step()

                # Evaluate on validation set
                model.eval()
                with torch.no_grad():
                    val_outputs = model(X_val_tensor)
                    val_rmse = evaluate_rmse(y_val_tensor.numpy(), val_outputs.view(-1).numpy())

                if val_rmse < best_rmse:
                    best_rmse = val_rmse
                    best_model_state = copy.deepcopy(model.state_dict())

                    # Generate predictions for the test set
                    with torch.no_grad():
                        test_outputs = model(X_test_tensor)
                        best_preds = test_outputs.view(-1).numpy()
                        # Pad the beginning of test predictions to match original test set length
                        # since sequence creation drops the first 'seq_length' elements
                        padding = np.full(seq_length, np.nan)
                        best_preds = np.concatenate((padding, best_preds))

    if best_preds is None:
        raise ValueError("Could not train LSTM. Check data lengths and sequence sizes.")

    # Calculate test RMSE ignoring NaN values
    valid_idx = ~np.isnan(best_preds)
    test_rmse = evaluate_rmse(y_test[valid_idx], best_preds[valid_idx])

    return best_preds, test_rmse, best_model_state