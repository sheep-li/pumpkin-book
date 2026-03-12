import argparse
import sys

def parse_args():
    parser = argparse.ArgumentParser(description="Soft Sensing Pipeline")
    parser.add_argument("lab_data_file", help="Path to the laboratory data file (.xlsx)")
    parser.add_argument("rt_data_file", help="Path to the real-time data file (.xlsx)")
    parser.add_argument("target_col", nargs="?", default=None, help="Target column to predict (optional)")
    parser.add_argument("-o", "--output", required=True, dest="output_file", help="Output file path (.xlsx)")

    return parser.parse_args()

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

def find_time_column(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
    time_keywords = ['time', 'date', '时间', '日期', 'timestamp']
    for col in df.columns:
        if str(col).lower() in time_keywords:
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except:
                pass
    raise ValueError("Could not find a valid time column in the dataset. Please ensure there is a datetime column or a column named 'time', 'date', or '时间'.")

def load_and_align_data(lab_file, rt_file):
    print("Loading datasets...")
    lab_df = pd.read_excel(lab_file)
    rt_df = pd.read_excel(rt_file)

    print("Detecting time columns...")
    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    print(f"Lab time column: {lab_time_col}, Real-time time column: {rt_time_col}")

    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    print("Aligning data using merge_asof...")
    aligned_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='nearest'
    )

    # Drop the right time col if it's different to avoid duplication, or just keep left
    if lab_time_col != rt_time_col and rt_time_col in aligned_df.columns:
        aligned_df = aligned_df.drop(columns=[rt_time_col])

    return aligned_df, lab_time_col

def perform_feature_selection(df, target_col, time_col, threshold=0.1):
    print(f"Performing correlation-based feature selection against {target_col}...")
    numeric_df = df.select_dtypes(include=[np.number])
    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column {target_col} is not numeric or not found in the aligned data.")

    correlations = numeric_df.corr()[target_col].drop(target_col)
    selected_features = correlations[correlations.abs() >= threshold].index.tolist()

    print(f"Selected {len(selected_features)} features out of {len(correlations)} based on correlation threshold {threshold}.")

    cols_to_keep = [time_col, target_col] + selected_features
    # Ensure no duplicates
    cols_to_keep = list(dict.fromkeys(cols_to_keep))
    return df[cols_to_keep], selected_features

class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim):
        super(LSTMModel, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).requires_grad_()
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).requires_grad_()
        out, (hn, cn) = self.lstm(x, (h0.detach(), c0.detach()))
        out = self.fc(out[:, -1, :])
        return out

def prepare_data_for_ml(train_df, val_df, test_df, features, target_col):
    X_train = train_df[features].values
    y_train = train_df[target_col].values

    X_val = val_df[features].values
    y_val = val_df[target_col].values

    X_test = test_df[features].values
    y_test = test_df[target_col].values

    scaler_X = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_val_scaled = scaler_X.transform(X_val)
    X_test_scaled = scaler_X.transform(X_test)

    scaler_y = StandardScaler()
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
    y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1)).flatten()
    y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).flatten()

    return (X_train_scaled, y_train_scaled,
            X_val_scaled, y_val_scaled,
            X_test_scaled, y_test_scaled,
            scaler_X, scaler_y)

def optimize_svr(X_train, y_train, X_val, y_val):
    print("Optimizing SVR...")
    best_rmse = float('inf')
    best_model = None
    best_params = {}

    C_values = [0.1, 1, 10]
    gamma_values = ['scale', 'auto', 0.1, 0.01]

    for C in C_values:
        for gamma in gamma_values:
            model = SVR(C=C, gamma=gamma)
            model.fit(X_train, y_train)
            preds = model.predict(X_val)
            rmse = np.sqrt(mean_squared_error(y_val, preds))
            if rmse < best_rmse:
                best_rmse = rmse
                best_model = model
                best_params = {'C': C, 'gamma': gamma}

    print(f"Best SVR Params: {best_params}, Val RMSE: {best_rmse:.4f}")
    return best_model

def optimize_pls(X_train, y_train, X_val, y_val):
    print("Optimizing PLS...")
    best_rmse = float('inf')
    best_model = None
    best_params = {}

    n_components = min(X_train.shape[1], 10) # check up to 10 components or max features
    max_components = range(1, n_components + 1)

    for n_c in max_components:
        model = PLSRegression(n_components=n_c)
        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        rmse = np.sqrt(mean_squared_error(y_val, preds))
        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model
            best_params = {'n_components': n_c}

    print(f"Best PLS Params: {best_params}, Val RMSE: {best_rmse:.4f}")
    return best_model

def optimize_lstm(X_train, y_train, X_val, y_val):
    print("Optimizing PyTorch LSTM...")

    # Reshape for LSTM [samples, time steps, features]
    # For simplicity, treating each sample as sequence length 1 here if not specifically a windowed dataset
    # You might want to implement a sliding window for real time-series, but sticking to 1 step to match SVR/PLS shape
    X_train_t = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    X_val_t = torch.tensor(X_val, dtype=torch.float32).unsqueeze(1)
    y_val_t = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)

    train_data = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_data, batch_size=32, shuffle=False)

    input_dim = X_train.shape[1]
    output_dim = 1

    best_rmse = float('inf')
    best_model_state = None
    best_params = {}

    hidden_dims = [16, 32]
    num_layers_list = [1, 2]
    learning_rates = [0.01, 0.001]
    epochs = 50

    for hidden_dim in hidden_dims:
        for num_layers in num_layers_list:
            for lr in learning_rates:
                model = LSTMModel(input_dim, hidden_dim, num_layers, output_dim)
                criterion = nn.MSELoss()
                optimizer = optim.Adam(model.parameters(), lr=lr)

                for epoch in range(epochs):
                    model.train()
                    for X_batch, y_batch in train_loader:
                        optimizer.zero_grad()
                        outputs = model(X_batch)
                        loss = criterion(outputs, y_batch)
                        loss.backward()
                        optimizer.step()

                model.eval()
                with torch.no_grad():
                    val_preds = model(X_val_t)
                    val_loss = criterion(val_preds, y_val_t)
                    rmse = torch.sqrt(val_loss).item()

                if rmse < best_rmse:
                    best_rmse = rmse
                    best_model_state = model.state_dict()
                    best_params = {'hidden_dim': hidden_dim, 'num_layers': num_layers, 'lr': lr}

    print(f"Best LSTM Params: {best_params}, Val RMSE: {best_rmse:.4f}")

    # Reconstruct best model
    best_model = LSTMModel(input_dim, best_params['hidden_dim'], best_params['num_layers'], output_dim)
    best_model.load_state_dict(best_model_state)
    return best_model

def sequential_split(df, time_col):
    print("Splitting data sequentially (70% train, 15% val, 15% test)...")
    df = df.sort_values(by=time_col).reset_index(drop=True)
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    print(f"Train size: {len(train_df)}, Val size: {len(val_df)}, Test size: {len(test_df)}")
    return train_df, val_df, test_df

def main():
    args = parse_args()
    print(f"Lab data file: {args.lab_data_file}")
    print(f"Real-time data file: {args.rt_data_file}")
    print(f"Target column: {args.target_col}")
    print(f"Output file: {args.output_file}")

    try:
        aligned_df, time_col = load_and_align_data(args.lab_data_file, args.rt_data_file)
        print(f"Aligned data shape: {aligned_df.shape}")

        # Handle NaN values
        aligned_df = aligned_df.dropna()
        print(f"Data shape after dropping NaNs: {aligned_df.shape}")

        target_col = args.target_col
        if not target_col:
            # Guess target column if not provided (assume first numeric col from lab data that is not time)
            # A more robust approach would be to require it or pick explicitly
            numeric_cols = aligned_df.select_dtypes(include=[np.number]).columns.tolist()
            if time_col in numeric_cols:
                numeric_cols.remove(time_col)
            if not numeric_cols:
                raise ValueError("No numeric columns available for target.")
            target_col = numeric_cols[0]
            print(f"Target column not provided. Auto-selected: {target_col}")

        # Feature selection
        selected_df, features = perform_feature_selection(aligned_df, target_col, time_col)

        # Split data
        train_df, val_df, test_df = sequential_split(selected_df, time_col)

        # Prepare data for ML
        X_train, y_train, X_val, y_val, X_test, y_test, scaler_X, scaler_y = prepare_data_for_ml(
            train_df, val_df, test_df, features, target_col
        )

        # Optimize models
        best_svr = optimize_svr(X_train, y_train, X_val, y_val)
        best_pls = optimize_pls(X_train, y_train, X_val, y_val)
        best_lstm = optimize_lstm(X_train, y_train, X_val, y_val)

        print("Evaluating models on test set...")

        # SVR evaluation
        svr_preds_scaled = best_svr.predict(X_test)
        svr_preds = scaler_y.inverse_transform(svr_preds_scaled.reshape(-1, 1)).flatten()

        # PLS evaluation
        pls_preds_scaled = best_pls.predict(X_test).flatten()
        pls_preds = scaler_y.inverse_transform(pls_preds_scaled.reshape(-1, 1)).flatten()

        # LSTM evaluation
        X_test_t = torch.tensor(X_test, dtype=torch.float32).unsqueeze(1)
        best_lstm.eval()
        with torch.no_grad():
            lstm_preds_scaled = best_lstm(X_test_t).numpy().flatten()
        lstm_preds = scaler_y.inverse_transform(lstm_preds_scaled.reshape(-1, 1)).flatten()

        # True values
        y_test_true = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()

        # Calculate RMSE
        svr_rmse = np.sqrt(mean_squared_error(y_test_true, svr_preds))
        pls_rmse = np.sqrt(mean_squared_error(y_test_true, pls_preds))
        lstm_rmse = np.sqrt(mean_squared_error(y_test_true, lstm_preds))

        print(f"Test RMSE - SVR: {svr_rmse:.4f}, PLS: {pls_rmse:.4f}, LSTM: {lstm_rmse:.4f}")

        # Output results to xlsx
        results_df = pd.DataFrame({
            'Time': test_df[time_col].values,
            f'True_{target_col}': y_test_true,
            'SVR_Prediction': svr_preds,
            'PLS_Prediction': pls_preds,
            'LSTM_Prediction': lstm_preds
        })

        # Add metrics as a separate sheet or right in the same file?
        # A simple approach is an ExcelWriter with multiple sheets
        print(f"Saving results to {args.output_file}...")
        with pd.ExcelWriter(args.output_file, engine='openpyxl') as writer:
            results_df.to_excel(writer, sheet_name='Predictions', index=False)

            metrics_df = pd.DataFrame({
                'Model': ['SVR', 'PLS', 'LSTM'],
                'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
            })
            metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

        print("Pipeline completed successfully.")

    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
