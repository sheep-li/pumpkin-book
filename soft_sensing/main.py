import argparse
import sys
import copy
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.model_selection import ParameterGrid

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

def detect_time_column(df):
    """Detect the time column based on common names or datetime dtype."""
    time_names = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']

    # Check for exact matches
    for col in df.columns:
        if str(col).lower() in time_names:
            return col

    # Check for datetime types
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Try to convert columns that might be dates
    for col in df.columns:
        if str(col).lower() in time_names or 'time' in str(col).lower() or 'date' in str(col).lower():
            try:
                pd.to_datetime(df[col])
                return col
            except (ValueError, TypeError):
                continue

    return None

def load_and_align_data(lab_file, rt_file):
    """Load and align laboratory and real-time data using merge_asof."""
    try:
        lab_df = pd.read_excel(lab_file)
        rt_df = pd.read_excel(rt_file)
    except Exception as e:
        print(f"Error loading Excel files: {e}")
        sys.exit(1)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    if not lab_time_col:
        print("Error: Could not detect time column in laboratory data.")
        sys.exit(1)
    if not rt_time_col:
        print("Error: Could not detect time column in real-time data.")
        sys.exit(1)

    print(f"Detected time columns - Lab: '{lab_time_col}', RT: '{rt_time_col}'")

    # Ensure they are datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort by time
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Merge using merge_asof with nearest
    # Lab data is left, RT data is right
    aligned_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='nearest')

    # Handle missing values by forward and backward filling
    aligned_df = aligned_df.ffill().bfill()

    return aligned_df

def split_data(df):
    """Sequentially split the data into 70% train, 15% validation, and 15% test."""
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    return train_df, val_df, test_df

def perform_feature_selection(train_df, target_col):
    """Select numeric features with |Pearson correlation| > 0.1 with the target."""
    numeric_df = train_df.select_dtypes(include=[np.number])

    if target_col not in numeric_df.columns:
        print(f"Error: Target column '{target_col}' not found or not numeric.")
        sys.exit(1)

    correlations = numeric_df.corrwith(numeric_df[target_col])

    # Exclude the target column itself for feature list
    correlations = correlations.drop(target_col)

    selected_features = correlations[correlations.abs() > 0.1].index.tolist()

    print(f"Selected features based on correlation (|r| > 0.1): {selected_features}")
    return selected_features

def train_svr(X_train, y_train, X_val, y_val):
    """Train SVR with hyperparameter grid search on validation set."""
    print("Training SVR...")
    param_grid = {
        'C': [0.1, 1, 10],
        'epsilon': [0.01, 0.1, 0.2]
    }

    best_rmse = float('inf')
    best_model = None
    best_params = None

    for params in ParameterGrid(param_grid):
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('svr', SVR(C=params['C'], epsilon=params['epsilon']))
        ])

        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_val)
        rmse = np.sqrt(mean_squared_error(y_val, preds))

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = pipeline
            best_params = params

    print(f"Best SVR Params: {best_params}, Val RMSE: {best_rmse:.4f}")
    return best_model

def train_pls(X_train, y_train, X_val, y_val):
    """Train PLS with hyperparameter grid search on validation set."""
    print("Training PLS...")
    max_components = min(X_train.shape[1], 10) # limit to 10 or number of features
    if max_components < 1:
        max_components = 1

    param_grid = {
        'n_components': list(range(1, max_components + 1))
    }

    best_rmse = float('inf')
    best_model = None
    best_params = None

    for params in ParameterGrid(param_grid):
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('pls', PLSRegression(n_components=params['n_components']))
        ])

        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_val).flatten()
        rmse = np.sqrt(mean_squared_error(y_val, preds))

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = pipeline
            best_params = params

    print(f"Best PLS Params: {best_params}, Val RMSE: {best_rmse:.4f}")
    return best_model

def create_sliding_windows(data, target, seq_length):
    """Create sliding window sequences for LSTM."""
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:(i + seq_length)])
        y.append(target[i + seq_length])
    return np.array(X), np.array(y)

class SimpleLSTM(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(SimpleLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def train_lstm(X_train, y_train, X_val, y_val):
    """Train LSTM with grid search over hyperparameters."""
    print("Training LSTM...")

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train_scaled = scaler_X.fit_transform(X_train)
    y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).flatten()

    X_val_scaled = scaler_X.transform(X_val)
    y_val_scaled = scaler_y.transform(y_val.values.reshape(-1, 1)).flatten()

    param_grid = {
        'seq_length': [3, 5],
        'hidden_size': [16, 32],
        'lr': [0.01, 0.001]
    }

    best_rmse = float('inf')
    best_model_info = None

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    for params in ParameterGrid(param_grid):
        seq_len = params['seq_length']
        if len(X_train_scaled) <= seq_len:
            continue

        X_train_seq, y_train_seq = create_sliding_windows(X_train_scaled, y_train_scaled, seq_len)
        X_val_seq, y_val_seq = create_sliding_windows(X_val_scaled, y_val_scaled, seq_len)

        if len(X_val_seq) == 0:
            continue

        train_dataset = TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32), torch.tensor(y_train_seq, dtype=torch.float32))
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)

        model = SimpleLSTM(input_size=X_train_scaled.shape[1], hidden_size=params['hidden_size']).to(device)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=params['lr'])

        epochs = 50
        best_val_loss = float('inf')
        best_model_state = None
        patience = 5
        patience_counter = 0

        X_val_tensor = torch.tensor(X_val_seq, dtype=torch.float32).to(device)
        y_val_tensor = torch.tensor(y_val_seq, dtype=torch.float32).to(device)

        for epoch in range(epochs):
            model.train()
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs.view(-1), batch_y.view(-1))
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                val_preds = model(X_val_tensor)
                val_loss = criterion(val_preds.view(-1), y_val_tensor.view(-1)).item()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                break

        # Load best state for this parameter set
        model.load_state_dict(best_model_state)
        model.eval()

        with torch.no_grad():
            val_preds = model(X_val_tensor).cpu().numpy().flatten()

        # Inverse transform to calculate actual RMSE
        val_preds_inv = scaler_y.inverse_transform(val_preds.reshape(-1, 1)).flatten()
        y_val_actual = scaler_y.inverse_transform(y_val_seq.reshape(-1, 1)).flatten()

        rmse = np.sqrt(mean_squared_error(y_val_actual, val_preds_inv))

        if rmse < best_rmse:
            best_rmse = rmse
            best_model_info = {
                'model_state': best_model_state,
                'params': params,
                'scaler_X': scaler_X,
                'scaler_y': scaler_y,
                'input_size': X_train_scaled.shape[1]
            }

    if best_model_info is None:
        return None

    print(f"Best LSTM Params: {best_model_info['params']}, Val RMSE: {best_rmse:.4f}")

    # Reconstruct best model
    best_model = SimpleLSTM(input_size=best_model_info['input_size'], hidden_size=best_model_info['params']['hidden_size'])
    best_model.load_state_dict(best_model_info['model_state'])
    best_model.to(device)

    return {
        'model': best_model,
        'params': best_model_info['params'],
        'scaler_X': best_model_info['scaler_X'],
        'scaler_y': best_model_info['scaler_y'],
        'device': device
    }

def evaluate_lstm(lstm_info, X_test, y_test):
    """Evaluate LSTM model on test set."""
    if lstm_info is None:
        return None, None

    model = lstm_info['model']
    params = lstm_info['params']
    scaler_X = lstm_info['scaler_X']
    scaler_y = lstm_info['scaler_y']
    device = lstm_info['device']
    seq_len = params['seq_length']

    if len(X_test) <= seq_len:
        return None, None

    X_test_scaled = scaler_X.transform(X_test)
    y_test_scaled = scaler_y.transform(y_test.values.reshape(-1, 1)).flatten()

    X_test_seq, y_test_seq = create_sliding_windows(X_test_scaled, y_test_scaled, seq_len)

    model.eval()
    with torch.no_grad():
        X_test_tensor = torch.tensor(X_test_seq, dtype=torch.float32).to(device)
        preds_scaled = model(X_test_tensor).cpu().numpy().flatten()

    preds = scaler_y.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()
    actuals = scaler_y.inverse_transform(y_test_seq.reshape(-1, 1)).flatten()

    rmse = np.sqrt(mean_squared_error(actuals, preds))

    # Pad predictions with NaNs at the beginning to match original test set length
    padded_preds = np.pad(preds, (seq_len, 0), constant_values=np.nan)

    return rmse, padded_preds

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Data Alignment and Modeling Pipeline")
    parser.add_argument("lab_data_file", help="Path to the laboratory data Excel file")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file")
    parser.add_argument("target_col", nargs="?", default=None, help="The target column name (optional)")
    parser.add_argument("-o", "--output_file", required=True, help="Path to the output Excel file")

    args = parser.parse_args()

    print(f"Lab data: {args.lab_data_file}")
    print(f"RT data: {args.rt_data_file}")
    print(f"Target: {args.target_col}")
    print(f"Output: {args.output_file}")

    aligned_df = load_and_align_data(args.lab_data_file, args.rt_data_file)
    print(f"Aligned data shape: {aligned_df.shape}")

    if args.target_col:
        if args.target_col not in aligned_df.columns:
            print(f"Error: Target column '{args.target_col}' not found in aligned data.")
            sys.exit(1)

        train_df, val_df, test_df = split_data(aligned_df)
        print(f"Train size: {len(train_df)}, Val size: {len(val_df)}, Test size: {len(test_df)}")

        selected_features = perform_feature_selection(train_df, args.target_col)

        if not selected_features:
            print("Warning: No features selected with absolute correlation > 0.1.")
            # Default to all numeric features except target if none selected
            numeric_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
            if args.target_col in numeric_cols:
                numeric_cols.remove(args.target_col)
            selected_features = numeric_cols

        if not selected_features:
            print("Error: No numeric features available for modeling.")
            sys.exit(1)

        X_train = train_df[selected_features]
        y_train = train_df[args.target_col]
        X_val = val_df[selected_features]
        y_val = val_df[args.target_col]
        X_test = test_df[selected_features]
        y_test = test_df[args.target_col]

        # Train models
        svr_model = train_svr(X_train, y_train, X_val, y_val)
        pls_model = train_pls(X_train, y_train, X_val, y_val)
        lstm_info = train_lstm(X_train, y_train, X_val, y_val)

        # Evaluate on test set
        print("\nEvaluating on Test Set...")
        results = {'Model': [], 'RMSE': []}

        # Create a DataFrame to hold test predictions
        predictions_df = test_df.copy()
        predictions_df = predictions_df.reset_index(drop=True)

        # SVR
        svr_preds = svr_model.predict(X_test)
        svr_rmse = np.sqrt(mean_squared_error(y_test, svr_preds))
        results['Model'].append('SVR')
        results['RMSE'].append(svr_rmse)
        predictions_df['SVR_Predict'] = svr_preds

        # PLS
        pls_preds = pls_model.predict(X_test).flatten()
        pls_rmse = np.sqrt(mean_squared_error(y_test, pls_preds))
        results['Model'].append('PLS')
        results['RMSE'].append(pls_rmse)
        predictions_df['PLS_Predict'] = pls_preds

        # LSTM
        lstm_rmse, lstm_preds = evaluate_lstm(lstm_info, X_test, y_test)
        if lstm_rmse is not None:
            results['Model'].append('LSTM')
            results['RMSE'].append(lstm_rmse)
            predictions_df['LSTM_Predict'] = lstm_preds

        metrics_df = pd.DataFrame(results)
        print("\nTest Set Metrics:")
        print(metrics_df.to_string(index=False))

        # Output to Excel with multiple sheets
        with pd.ExcelWriter(args.output_file) as writer:
            aligned_df.to_excel(writer, sheet_name='Aligned_Data', index=False)
            predictions_df.to_excel(writer, sheet_name='Predictions', index=False)
            metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

        print(f"\nResults saved to {args.output_file}")
    else:
        # Just output aligned data if no target is specified
        aligned_df.to_excel(args.output_file, index=False)
        print(f"Aligned data saved to {args.output_file}")

if __name__ == "__main__":
    main()
