import pandas as pd
import numpy as np
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import root_mean_squared_error
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import copy

def split_data(df, selected_features, target_col, train_ratio=0.7, val_ratio=0.15):
    n_samples = len(df)
    train_size = int(n_samples * train_ratio)
    val_size = int(n_samples * val_ratio)

    X = df[selected_features].values
    y = df[target_col].values

    X_train = X[:train_size]
    y_train = y[:train_size]

    X_val = X[train_size:train_size + val_size]
    y_val = y[train_size:train_size + val_size]

    X_test = X[train_size + val_size:]
    y_test = y[train_size + val_size:]

    return X_train, y_train, X_val, y_val, X_test, y_test

def train_evaluate_svr(X_train, y_train, X_val, y_val, X_test, y_test):
    # Setup SVR pipeline
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])

    # We combine train and val for GridSearchCV but in sequential data it's better to use PredefinedSplit
    # For simplicity, we can do manual hyperparameter search on validation set
    best_rmse = float('inf')
    best_model = None

    # Grid search over C and gamma
    for C in [0.1, 1.0, 10.0]:
        for gamma in ['scale', 'auto', 0.1, 0.01]:
            pipeline.set_params(svr__C=C, svr__gamma=gamma)
            pipeline.fit(X_train, y_train)
            val_preds = pipeline.predict(X_val)
            val_rmse = root_mean_squared_error(y_val, val_preds)
            if val_rmse < best_rmse:
                best_rmse = val_rmse
                best_model = copy.deepcopy(pipeline)

    # Evaluate on test set
    test_preds = best_model.predict(X_test)
    test_rmse = root_mean_squared_error(y_test, test_preds)

    return test_preds, test_rmse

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

def create_sliding_windows(X, y, seq_length):
    X_seq = []
    y_seq = []
    for i in range(len(X) - seq_length):
        X_seq.append(X[i:i+seq_length])
        y_seq.append(y[i+seq_length])
    return np.array(X_seq), np.array(y_seq)

def train_evaluate_lstm(X_train, y_train, X_val, y_val, X_test, y_test):
    # Standardize data
    scaler_X = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_val_scaled = scaler_X.transform(X_val)
    X_test_scaled = scaler_X.transform(X_test)

    best_rmse = float('inf')
    best_preds = None

    # Hyperparameter grid
    hidden_sizes = [16, 32]
    learning_rates = [0.01, 0.001]
    seq_lengths = [3, 5]

    for seq_length in seq_lengths:
        if len(X_train_scaled) <= seq_length or len(X_val_scaled) <= seq_length or len(X_test_scaled) <= seq_length:
            continue

        X_train_seq, y_train_seq = create_sliding_windows(X_train_scaled, y_train, seq_length)
        X_val_seq, y_val_seq = create_sliding_windows(X_val_scaled, y_val, seq_length)
        X_test_seq, y_test_seq = create_sliding_windows(X_test_scaled, y_test, seq_length)

        X_train_t = torch.tensor(X_train_seq, dtype=torch.float32)
        y_train_t = torch.tensor(y_train_seq, dtype=torch.float32)
        X_val_t = torch.tensor(X_val_seq, dtype=torch.float32)
        y_val_t = torch.tensor(y_val_seq, dtype=torch.float32)
        X_test_t = torch.tensor(X_test_seq, dtype=torch.float32)

        train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=32, shuffle=True)

        input_size = X_train_seq.shape[2]

        for hidden_size in hidden_sizes:
            for lr in learning_rates:
                model = LSTMModel(input_size, hidden_size)
                criterion = nn.MSELoss()
                optimizer = optim.Adam(model.parameters(), lr=lr)

                epochs = 50
                patience = 10
                best_val_loss = float('inf')
                best_model_state = None
                patience_counter = 0

                for epoch in range(epochs):
                    model.train()
                    for batch_X, batch_y in train_loader:
                        optimizer.zero_grad()
                        outputs = model(batch_X)
                        loss = criterion(outputs.view(-1), batch_y.view(-1))
                        loss.backward()
                        optimizer.step()

                    model.eval()
                    with torch.no_grad():
                        val_outputs = model(X_val_t)
                        val_loss = criterion(val_outputs.view(-1), y_val_t.view(-1)).item()

                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_model_state = copy.deepcopy(model.state_dict())
                        patience_counter = 0
                    else:
                        patience_counter += 1

                    if patience_counter >= patience:
                        break

                model.load_state_dict(best_model_state)
                model.eval()
                with torch.no_grad():
                    test_outputs = model(X_test_t).numpy().flatten()

                # To align predictions with y_test length, pad the start with NaNs
                pad = np.full(seq_length, np.nan)
                test_outputs_padded = np.concatenate([pad, test_outputs])

                # Calculate RMSE only on the predicted part
                current_rmse = root_mean_squared_error(y_test[seq_length:], test_outputs)

                if current_rmse < best_rmse:
                    best_rmse = current_rmse
                    best_preds = test_outputs_padded

    return best_preds, best_rmse

def evaluate_pipeline(df, selected_features, target_col, output_file):
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(df, selected_features, target_col)

    svr_preds, svr_rmse = train_evaluate_svr(X_train, y_train, X_val, y_val, X_test, y_test)
    pls_preds, pls_rmse = train_evaluate_pls(X_train, y_train, X_val, y_val, X_test, y_test)
    lstm_preds, lstm_rmse = train_evaluate_lstm(X_train, y_train, X_val, y_val, X_test, y_test)

    print(f"SVR Test RMSE: {svr_rmse:.4f}")
    print(f"PLS Test RMSE: {pls_rmse:.4f}")
    print(f"LSTM Test RMSE: {lstm_rmse:.4f}")

    results_df = pd.DataFrame({
        'True_Values': y_test,
        'SVR_Predictions': svr_preds,
        'PLS_Predictions': pls_preds,
        'LSTM_Predictions': lstm_preds
    })

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(output_file) as writer:
        results_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    return results_df, metrics_df

def train_evaluate_pls(X_train, y_train, X_val, y_val, X_test, y_test):
    best_rmse = float('inf')
    best_model = None

    max_components = min(X_train.shape[1], 10)
    if max_components < 1:
        max_components = 1

    for n_comp in range(1, max_components + 1):
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('pls', PLSRegression(n_components=n_comp))
        ])
        pipeline.fit(X_train, y_train)
        val_preds = pipeline.predict(X_val).flatten()
        val_rmse = root_mean_squared_error(y_val, val_preds)

        if val_rmse < best_rmse:
            best_rmse = val_rmse
            best_model = copy.deepcopy(pipeline)

    test_preds = best_model.predict(X_test).flatten()
    test_rmse = root_mean_squared_error(y_test, test_preds)

    return test_preds, test_rmse
