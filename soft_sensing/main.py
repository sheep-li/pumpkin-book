import argparse
import pandas as pd
import numpy as np
import warnings
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings('ignore')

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

def detect_time_column(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    time_keywords = ['time', 'date', '时间', '日期']
    for col in df.columns:
        if any(keyword in str(col).lower() for keyword in time_keywords):
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except Exception:
                pass
    raise ValueError("Could not automatically detect a time column.")

def main():
    parser = argparse.ArgumentParser(description="Soft sensing data alignment and model evaluation.")
    parser.add_argument("lab_data_file", help="Path to the lab data Excel file.")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file.")
    parser.add_argument("target_col", nargs="?", default=None, help="Target column for the models. If not provided, assumed to be the only column in lab data besides time.")
    parser.add_argument("-o", "--output", dest="output_file", required=True, help="Path to the output Excel file.")

    args = parser.parse_args()

    print(f"Lab Data: {args.lab_data_file}")
    print(f"Real-Time Data: {args.rt_data_file}")
    print(f"Target Column: {args.target_col}")
    print(f"Output File: {args.output_file}")

    # Data loading
    print("Loading data...")
    lab_df = pd.read_excel(args.lab_data_file)
    rt_df = pd.read_excel(args.rt_data_file)

    # Time column detection
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)
    print(f"Detected lab time column: {lab_time_col}")
    print(f"Detected real-time time column: {rt_time_col}")

    # Data alignment
    lab_df = lab_df.sort_values(by=lab_time_col).dropna(subset=[lab_time_col])
    rt_df = rt_df.sort_values(by=rt_time_col).dropna(subset=[rt_time_col])

    # Check target column
    target_col = args.target_col
    if not target_col:
        cols = [c for c in lab_df.columns if c != lab_time_col]
        if len(cols) == 1:
            target_col = cols[0]
        else:
            raise ValueError(f"Could not automatically determine target column. Available columns besides time: {cols}")

    if target_col not in lab_df.columns:
        raise ValueError(f"Target column '{target_col}' not found in lab data.")

    print("Aligning data using merge_asof...")
    # Use lab_time_col for the merge (rename rt_time_col temporarily or use left_on/right_on)
    # We rename rt_time_col to lab_time_col so merge_asof works nicely on 'on'
    if rt_time_col != lab_time_col:
        rt_df = rt_df.rename(columns={rt_time_col: lab_time_col})

    aligned_df = pd.merge_asof(lab_df, rt_df, on=lab_time_col, direction='nearest')

    # Drop rows where target is missing
    aligned_df = aligned_df.dropna(subset=[target_col])

    print(f"Data aligned. Resulting shape: {aligned_df.shape}")

    # Feature selection based on correlation
    print("Performing correlation-based feature selection...")
    # Select only numeric columns for correlation
    numeric_df = aligned_df.select_dtypes(include=[np.number])
    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column '{target_col}' must be numeric.")

    correlations = numeric_df.corr()[target_col].drop(target_col).abs()

    # Select features with correlation > 0.1 (arbitrary threshold, could be parametrized)
    # Or just select top K features. Let's select features with correlation > 0.05
    threshold = 0.05
    selected_features = correlations[correlations > threshold].index.tolist()

    if not selected_features:
        print("Warning: No features found with correlation above threshold. Using all numeric features.")
        selected_features = correlations.index.tolist()

    print(f"Selected {len(selected_features)} features: {selected_features}")

    X = aligned_df[selected_features].values
    y = aligned_df[target_col].values
    time_series = aligned_df[lab_time_col].values

    # Sequential train/val/test split (70% / 15% / 15%)
    n_samples = len(X)
    train_end = int(n_samples * 0.7)
    val_end = int(n_samples * 0.85)

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    test_time = time_series[val_end:]
    test_actuals = y_test

    print(f"Data split: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")

    # Scaling
    scaler_X = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_val_scaled = scaler_X.transform(X_val)
    X_test_scaled = scaler_X.transform(X_test)

    scaler_y = StandardScaler()
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
    y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1)).ravel()

    # --- Model: SVR ---
    print("\n--- Training SVR ---")
    svr_best_model = None
    svr_best_val_rmse = float('inf')
    svr_best_params = {}

    for C in [0.1, 1, 10]:
        for epsilon in [0.01, 0.1, 0.2]:
            for gamma in ['scale', 'auto']:
                model = SVR(kernel='rbf', C=C, epsilon=epsilon, gamma=gamma)
                model.fit(X_train_scaled, y_train_scaled)
                preds = model.predict(X_val_scaled)
                # inverse transform to calculate rmse
                preds_inv = scaler_y.inverse_transform(preds.reshape(-1, 1)).ravel()
                rmse = np.sqrt(mean_squared_error(y_val, preds_inv))
                if rmse < svr_best_val_rmse:
                    svr_best_val_rmse = rmse
                    svr_best_model = model
                    svr_best_params = {'C': C, 'epsilon': epsilon, 'gamma': gamma}

    print(f"SVR best params: {svr_best_params}, Val RMSE: {svr_best_val_rmse:.4f}")

    # --- Model: PLS ---
    print("\n--- Training PLS ---")
    pls_best_model = None
    pls_best_val_rmse = float('inf')
    pls_best_params = {}

    max_components = min(10, len(selected_features))
    for n_comp in range(1, max_components + 1):
        model = PLSRegression(n_components=n_comp)
        model.fit(X_train_scaled, y_train_scaled)
        preds = model.predict(X_val_scaled)
        preds_inv = scaler_y.inverse_transform(preds.reshape(-1, 1)).ravel()
        rmse = np.sqrt(mean_squared_error(y_val, preds_inv))
        if rmse < pls_best_val_rmse:
            pls_best_val_rmse = rmse
            pls_best_model = model
            pls_best_params = {'n_components': n_comp}

    print(f"PLS best params: {pls_best_params}, Val RMSE: {pls_best_val_rmse:.4f}")

    # --- Model: LSTM ---
    print("\n--- Training LSTM ---")
    lstm_best_model = None
    lstm_best_val_rmse = float('inf')
    lstm_best_params = {}

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Define hyperparameter grid for LSTM
    seq_lengths = [3, 5]
    hidden_sizes = [16, 32]
    learning_rates = [0.01, 0.001]
    num_epochs = 50
    batch_size = 16

    for seq_len in seq_lengths:
        if len(X_train_scaled) <= seq_len or len(X_val_scaled) <= seq_len:
            continue

        X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train_scaled, seq_len)
        X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val_scaled, seq_len)

        train_dataset = TensorDataset(torch.Tensor(X_train_seq), torch.Tensor(y_train_seq))
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        val_inputs = torch.Tensor(X_val_seq).to(device)

        for hidden_size in hidden_sizes:
            for lr in learning_rates:
                model = LSTMModel(input_size=len(selected_features), hidden_size=hidden_size).to(device)
                criterion = nn.MSELoss()
                optimizer = optim.Adam(model.parameters(), lr=lr)

                # Training loop
                model.train()
                for epoch in range(num_epochs):
                    for inputs, targets in train_loader:
                        inputs, targets = inputs.to(device), targets.to(device)

                        optimizer.zero_grad()
                        outputs = model(inputs)
                        loss = criterion(outputs.squeeze(), targets)
                        loss.backward()
                        optimizer.step()

                # Validation
                model.eval()
                with torch.no_grad():
                    val_preds = model(val_inputs).cpu().numpy().reshape(-1, 1)
                    val_preds_inv = scaler_y.inverse_transform(val_preds).ravel()
                    y_val_seq_inv = scaler_y.inverse_transform(y_val_seq.reshape(-1, 1)).ravel()

                    rmse = np.sqrt(mean_squared_error(y_val_seq_inv, val_preds_inv))

                    if rmse < lstm_best_val_rmse:
                        lstm_best_val_rmse = rmse
                        import copy
                        lstm_best_model = copy.deepcopy(model)
                        lstm_best_params = {'seq_len': seq_len, 'hidden_size': hidden_size, 'lr': lr}

    print(f"LSTM best params: {lstm_best_params}, Val RMSE: {lstm_best_val_rmse:.4f}")

    # --- Evaluation on Test Set ---
    print("\n--- Evaluating Models on Test Set ---")
    results_summary = []
    test_preds_df = pd.DataFrame({'Time': test_time, 'Actual': test_actuals})

    # SVR Test
    if svr_best_model is not None:
        svr_test_preds = svr_best_model.predict(X_test_scaled)
        svr_test_preds_inv = scaler_y.inverse_transform(svr_test_preds.reshape(-1, 1)).ravel()
        svr_test_rmse = np.sqrt(mean_squared_error(y_test, svr_test_preds_inv))
        results_summary.append({'Model': 'SVR', 'Test RMSE': svr_test_rmse, 'Best Params': str(svr_best_params)})
        test_preds_df['SVR_Predicted'] = svr_test_preds_inv

    # PLS Test
    if pls_best_model is not None:
        pls_test_preds = pls_best_model.predict(X_test_scaled)
        pls_test_preds_inv = scaler_y.inverse_transform(pls_test_preds.reshape(-1, 1)).ravel()
        pls_test_rmse = np.sqrt(mean_squared_error(y_test, pls_test_preds_inv))
        results_summary.append({'Model': 'PLS', 'Test RMSE': pls_test_rmse, 'Best Params': str(pls_best_params)})
        test_preds_df['PLS_Predicted'] = pls_test_preds_inv

    # LSTM Test
    if lstm_best_model is not None:
        seq_len = lstm_best_params['seq_len']
        if len(X_test_scaled) > seq_len:
            # We need to prepend some data from val set to get predictions for the start of test set
            X_val_test_combined = np.concatenate((X_val_scaled[-seq_len:], X_test_scaled))
            y_val_test_combined = np.concatenate((y_val_scaled[-seq_len:], y_test))

            X_test_seq, y_test_seq = create_sequences(X_val_test_combined, y_val_test_combined, seq_len)

            lstm_best_model.eval()
            test_inputs = torch.Tensor(X_test_seq).to(device)
            with torch.no_grad():
                lstm_test_preds = lstm_best_model(test_inputs).cpu().numpy().reshape(-1, 1)
                lstm_test_preds_inv = scaler_y.inverse_transform(lstm_test_preds).ravel()

                # Align length
                if len(lstm_test_preds_inv) == len(y_test):
                    lstm_test_rmse = np.sqrt(mean_squared_error(y_test, lstm_test_preds_inv))
                    results_summary.append({'Model': 'LSTM', 'Test RMSE': lstm_test_rmse, 'Best Params': str(lstm_best_params)})
                    test_preds_df['LSTM_Predicted'] = lstm_test_preds_inv
                else:
                    print(f"LSTM prediction length mismatch: Expected {len(y_test)}, got {len(lstm_test_preds_inv)}")
        else:
            print("Test set too small for LSTM sequence length.")

    summary_df = pd.DataFrame(results_summary)
    print("\nTest Results Summary:")
    print(summary_df)

    # --- Save Results to Excel ---
    print(f"\nSaving results to {args.output_file}...")
    with pd.ExcelWriter(args.output_file, engine='openpyxl') as writer:
        summary_df.to_excel(writer, sheet_name='Summary', index=False)
        test_preds_df.to_excel(writer, sheet_name='Test_Predictions', index=False)

    print("Process completed successfully.")

if __name__ == "__main__":
    main()
