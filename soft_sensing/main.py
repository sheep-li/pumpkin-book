import argparse
import pandas as pd
from soft_sensing.data_processor import load_and_align_data, split_data, select_features
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import ParameterGrid
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import copy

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
    xs = []
    ys = []
    for i in range(len(X) - seq_length):
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length])
    return np.array(xs), np.array(ys)

def tune_and_train_lstm(X_train, y_train, X_val, y_val, X_test, y_test):
    print("Tuning LSTM...")

    # Standardize data first
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train_scaled = scaler_X.fit_transform(X_train)
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()

    X_val_scaled = scaler_X.transform(X_val)
    y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1)).flatten()

    X_test_scaled = scaler_X.transform(X_test)
    y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).flatten()

    param_grid = {
        'hidden_size': [16, 32],
        'lr': [0.001, 0.01],
        'seq_length': [3, 5]
    }

    best_rmse = float('inf')
    best_model_state = None
    best_params = None
    best_seq_length = None

    for params in ParameterGrid(param_grid):
        seq_length = params['seq_length']
        hidden_size = params['hidden_size']
        lr = params['lr']

        # Adjust dataset based on seq_length. Skip if dataset too small.
        if len(X_train_scaled) <= seq_length or len(X_val_scaled) <= seq_length:
            continue

        X_tr_seq, y_tr_seq = create_sequences(X_train_scaled, y_train_scaled, seq_length)
        X_va_seq, y_va_seq = create_sequences(X_val_scaled, y_val_scaled, seq_length)

        train_dataset = TensorDataset(torch.tensor(X_tr_seq, dtype=torch.float32), torch.tensor(y_tr_seq, dtype=torch.float32))
        val_dataset = TensorDataset(torch.tensor(X_va_seq, dtype=torch.float32), torch.tensor(y_va_seq, dtype=torch.float32))

        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

        model = LSTMModel(input_size=X_train.shape[1], hidden_size=hidden_size)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=lr)

        epochs = 50
        patience = 5
        no_improve = 0
        best_val_loss = float('inf')
        current_best_model_state = None

        for epoch in range(epochs):
            model.train()
            for batch_x, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_x)
                loss = criterion(outputs.view(-1), batch_y.view(-1))
                loss.backward()
                optimizer.step()

            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    outputs = model(batch_x)
                    loss = criterion(outputs.view(-1), batch_y.view(-1))
                    val_loss += loss.item() * batch_x.size(0)
            val_loss /= len(val_dataset)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                no_improve = 0
                current_best_model_state = copy.deepcopy(model.state_dict())
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        # Evaluate on validation using original scale for comparison
        model.load_state_dict(current_best_model_state)
        model.eval()
        with torch.no_grad():
            val_preds_scaled = model(torch.tensor(X_va_seq, dtype=torch.float32)).view(-1).numpy()

        val_preds = scaler_y.inverse_transform(val_preds_scaled.reshape(-1, 1)).flatten()
        actual_y_val = scaler_y.inverse_transform(y_va_seq.reshape(-1, 1)).flatten()
        rmse = root_mean_squared_error(actual_y_val, val_preds)

        if rmse < best_rmse:
            best_rmse = rmse
            best_model_state = current_best_model_state
            best_params = params
            best_seq_length = seq_length

    print(f"Best LSTM params: {best_params}, Val RMSE: {best_rmse:.4f}")

    # Predict on Test Set using best model
    X_te_seq, y_te_seq = create_sequences(X_test_scaled, y_test_scaled, best_seq_length)
    final_model = LSTMModel(input_size=X_train.shape[1], hidden_size=best_params['hidden_size'])
    final_model.load_state_dict(best_model_state)
    final_model.eval()

    with torch.no_grad():
        test_preds_scaled = final_model(torch.tensor(X_te_seq, dtype=torch.float32)).view(-1).numpy()

    test_preds = scaler_y.inverse_transform(test_preds_scaled.reshape(-1, 1)).flatten()

    # Return predictions, we pad the start with NaNs to align with original test size
    padding = np.full(best_seq_length, np.nan)
    padded_preds = np.concatenate([padding, test_preds])

    return padded_preds

def tune_and_train_svr(X_train, y_train, X_val, y_val):
    print("Tuning SVR...")
    param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__epsilon': [0.01, 0.1, 0.2]
    }

    best_rmse = float('inf')
    best_model = None
    best_params = None

    for params in ParameterGrid(param_grid):
        model = Pipeline([
            ('scaler', StandardScaler()),
            ('svr', SVR(C=params['svr__C'], epsilon=params['svr__epsilon']))
        ])
        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        rmse = root_mean_squared_error(y_val, preds)

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model
            best_params = params

    print(f"Best SVR params: {best_params}, Val RMSE: {best_rmse:.4f}")
    return best_model

def tune_and_train_pls(X_train, y_train, X_val, y_val):
    print("Tuning PLS...")
    max_components = min(10, X_train.shape[1])
    param_grid = {
        'pls__n_components': range(1, max_components + 1)
    }

    best_rmse = float('inf')
    best_model = None
    best_params = None

    for params in ParameterGrid(param_grid):
        model = Pipeline([
            ('scaler', StandardScaler()),
            ('pls', PLSRegression(n_components=params['pls__n_components']))
        ])
        model.fit(X_train, y_train)
        preds = model.predict(X_val).flatten()
        rmse = root_mean_squared_error(y_val, preds)

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model
            best_params = params

    print(f"Best PLS params: {best_params}, Val RMSE: {best_rmse:.4f}")
    return best_model

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Data Alignment and Modeling Pipeline")
    parser.add_argument("lab_data", help="Path to the laboratory data Excel file")
    parser.add_argument("rt_data", help="Path to the real-time data Excel file")
    parser.add_argument("-o", "--output", required=True, help="Path to the output Excel file for test results")
    parser.add_argument("-t", "--target", required=True, help="Name of the target variable column")

    args = parser.parse_args()

    print("Loading and aligning data...")
    aligned_df = load_and_align_data(args.lab_data, args.rt_data)
    print(f"Data aligned. Total records: {len(aligned_df)}")

    print("Splitting data into train, val, and test sets...")
    train_df, val_df, test_df = split_data(aligned_df)
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    print("Selecting features based on correlation...")
    selected_features = select_features(train_df, args.target)
    print(f"Selected features ({len(selected_features)}): {selected_features}")

    if not selected_features:
        print("No features selected (correlation <= 0.1). Exiting.")
        return

    X_train = train_df[selected_features].values
    y_train = train_df[args.target].values
    X_val = val_df[selected_features].values
    y_val = val_df[args.target].values
    X_test = test_df[selected_features].values
    y_test = test_df[args.target].values

    # Train SVR and PLS
    svr_model = tune_and_train_svr(X_train, y_train, X_val, y_val)
    pls_model = tune_and_train_pls(X_train, y_train, X_val, y_val)

    # Train LSTM
    lstm_preds = tune_and_train_lstm(X_train, y_train, X_val, y_val, X_test, y_test)

    # Predictions
    svr_preds = svr_model.predict(X_test)
    pls_preds = pls_model.predict(X_test).flatten()

    # Calculate Test RMSE
    # For LSTM, we ignore the initial padded NaNs
    valid_lstm_idx = ~np.isnan(lstm_preds)

    svr_rmse = root_mean_squared_error(y_test, svr_preds)
    pls_rmse = root_mean_squared_error(y_test, pls_preds)
    lstm_rmse = root_mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx])

    print("\nTest Set Results:")
    print(f"SVR RMSE: {svr_rmse:.4f}")
    print(f"PLS RMSE: {pls_rmse:.4f}")
    print(f"LSTM RMSE: {lstm_rmse:.4f}")

    # Output to Excel
    print(f"\nSaving results to {args.output}...")
    results_df = test_df.copy()
    results_df['SVR_Predictions'] = svr_preds
    results_df['PLS_Predictions'] = pls_preds
    results_df['LSTM_Predictions'] = lstm_preds

    # Create a summary DataFrame
    summary_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output) as writer:
        results_df.to_excel(writer, sheet_name='Predictions', index=False)
        summary_df.to_excel(writer, sheet_name='Metrics', index=False)

    print("Pipeline complete.")

if __name__ == "__main__":
    main()
