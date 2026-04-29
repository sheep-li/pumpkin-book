import argparse
import pandas as pd
import numpy as np
import copy
import torch
import torch.nn as torch_nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import ParameterGrid

def train_svr_model(X_train, y_train, X_val, y_val):
    print("Training SVR...")
    best_rmse = float('inf')
    best_model = None
    best_params = None

    param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__epsilon': [0.01, 0.1, 0.2]
    }

    for params in ParameterGrid(param_grid):
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('svr', SVR(kernel='rbf', C=params['svr__C'], epsilon=params['svr__epsilon']))
        ])

        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_val)
        rmse = root_mean_squared_error(y_val, preds)

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = pipeline
            best_params = params

    print(f"Best SVR validation RMSE: {best_rmse:.4f} with params: {best_params}")
    return best_model

def train_pls_model(X_train, y_train, X_val, y_val):
    print("Training PLS...")
    best_rmse = float('inf')
    best_model = None
    best_params = None

    max_components = min(X_train.shape[1], 10)
    if max_components < 1:
         max_components = 1

    param_grid = {
        'pls__n_components': list(range(1, max_components + 1))
    }

    for params in ParameterGrid(param_grid):
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('pls', PLSRegression(n_components=params['pls__n_components']))
        ])

        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_val).flatten()
        rmse = root_mean_squared_error(y_val, preds)

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = pipeline
            best_params = params

    print(f"Best PLS validation RMSE: {best_rmse:.4f} with params: {best_params}")
    return best_model

class LSTMModel(torch_nn.Module):
    def __init__(self, input_size, hidden_size):
        super(LSTMModel, self).__init__()
        self.lstm = torch_nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = torch_nn.Linear(hidden_size, 1)

    def forward(self, x):
        _, (hn, _) = self.lstm(x)
        out = self.fc(hn[-1])
        return out

def create_sliding_windows(X, y, seq_length):
    X_windows, y_windows = [], []
    for i in range(len(X) - seq_length):
        X_windows.append(X[i:i+seq_length])
        y_windows.append(y[i+seq_length])
    return np.array(X_windows), np.array(y_windows)

def train_lstm_model(X_train, y_train, X_val, y_val):
    print("Training PyTorch LSTM...")
    # Scale data for LSTM
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    best_rmse = float('inf')
    best_model_state = None
    best_params = None
    best_seq_length = None

    param_grid = {
        'hidden_size': [16, 32],
        'lr': [0.01, 0.001],
        'seq_length': [3, 5]
    }

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    for params in ParameterGrid(param_grid):
        seq_length = params['seq_length']

        if len(X_train_scaled) <= seq_length or len(X_val_scaled) <= seq_length:
            continue

        X_tr_w, y_tr_w = create_sliding_windows(X_train_scaled, y_train, seq_length)
        X_v_w, y_v_w = create_sliding_windows(X_val_scaled, y_val, seq_length)

        X_tr_t = torch.tensor(X_tr_w, dtype=torch.float32).to(device)
        y_tr_t = torch.tensor(y_tr_w, dtype=torch.float32).view(-1, 1).to(device)
        X_v_t = torch.tensor(X_v_w, dtype=torch.float32).to(device)
        y_v_t = torch.tensor(y_v_w, dtype=torch.float32).view(-1, 1).to(device)

        train_dataset = TensorDataset(X_tr_t, y_tr_t)
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

        model = LSTMModel(input_size=X_train.shape[1], hidden_size=params['hidden_size']).to(device)
        criterion = torch_nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=params['lr'])

        epochs = 50
        patience = 5
        best_val_loss = float('inf')
        epochs_no_improve = 0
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
            with torch.no_grad():
                val_outputs = model(X_v_t)
                val_loss = criterion(val_outputs.view(-1), y_v_t.view(-1)).item()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_no_improve = 0
                current_best_model_state = copy.deepcopy(model.state_dict())
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    break

        rmse = np.sqrt(best_val_loss)
        if rmse < best_rmse:
            best_rmse = rmse
            best_model_state = current_best_model_state
            best_params = params
            best_seq_length = seq_length

    print(f"Best LSTM validation RMSE: {best_rmse:.4f} with params: {best_params}")

    # Reconstruct the best model
    best_model = LSTMModel(input_size=X_train.shape[1], hidden_size=best_params['hidden_size']).to(device)
    if best_model_state:
        best_model.load_state_dict(best_model_state)
    best_model.eval()

    return best_model, scaler, best_seq_length, device

def align_data(lab_file, rt_file):
    print("Loading data...")
    # Read first 10 rows to parse columns correctly
    try:
        lab_sample = pd.read_excel(lab_file, nrows=10)
        rt_sample = pd.read_excel(rt_file, nrows=10)
    except Exception as e:
        raise ValueError(f"Error reading excel files: {e}")

    # Find time columns by looking for common names or parsing dates
    def find_time_col(df):
        common_names = ['time', 'date', 'timestamp', 'datetime']
        for col in df.columns:
            if str(col).lower() in common_names:
                return col
        # If not found by name, try parsing the first 10 rows (excluding purely numeric columns)
        for col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                try:
                    pd.to_datetime(df[col])
                    return col
                except:
                    pass
        raise ValueError("Could not find a valid time column in the dataset.")

    lab_time_col = find_time_col(lab_sample)
    rt_time_col = find_time_col(rt_sample)

    print(f"Detected laboratory time column: {lab_time_col}")
    print(f"Detected real-time time column: {rt_time_col}")

    # Load full datasets
    lab_df = pd.read_excel(lab_file)
    rt_df = pd.read_excel(rt_file)

    # Convert time columns to datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Drop NaNs in time columns
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort dataframes by time for merge_asof
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Align data using merge_asof with direction='backward'
    # Laboratory data is the base (left) because it contains sparse target measurements
    print("Aligning data...")
    merged_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='backward')

    # Drop rows where no real-time match was found (check non-time real-time columns)
    rt_cols_to_check = [col for col in rt_df.columns if col != rt_time_col]
    merged_df = merged_df.dropna(subset=rt_cols_to_check, how='all').reset_index(drop=True)

    return merged_df, lab_time_col

def split_and_select_features(df, target_col):
    """
    Chronologically splits data into 70% training, 15% validation, and 15% testing.
    Performs correlation-based feature selection on the training set.
    """
    print("Splitting data...")
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    print("Performing feature selection on training set...")
    # Strict filter for numeric columns
    numeric_train = train_df.select_dtypes(include=[np.number])

    if target_col not in numeric_train.columns:
        raise ValueError(f"Target column '{target_col}' must be numeric.")

    # Calculate Pearson correlation with target
    correlations = numeric_train.corr()[target_col].abs()

    # Select features with correlation > 0.1
    # Exclude target itself from features
    selected_features = correlations[(correlations > 0.1) & (correlations.index != target_col)].index.tolist()

    print(f"Selected {len(selected_features)} features based on correlation.")

    return train_df, val_df, test_df, selected_features

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Soft Sensing Machine Learning Pipeline")
    parser.add_argument("lab_data", help="Path to laboratory data .xlsx file")
    parser.add_argument("rt_data", help="Path to real-time data .xlsx file")
    parser.add_argument("-o", "--output", default="output.xlsx", help="Path to output .xlsx file")

    args = parser.parse_args()

    merged_data, lab_time_col = align_data(args.lab_data, args.rt_data)
    print(f"Data alignment complete. Merged shape: {merged_data.shape}")

    # Identify target column: assuming there's one main numeric column in lab data that isn't the time column
    # We can infer it by looking at the original lab data columns
    lab_sample = pd.read_excel(args.lab_data, nrows=1)
    lab_numeric_cols = lab_sample.select_dtypes(include=[np.number]).columns.tolist()
    if not lab_numeric_cols:
         raise ValueError("No numeric target column found in laboratory data.")
    target_col = lab_numeric_cols[0] # Assume the first numeric column is the target
    print(f"Inferred target column: {target_col}")

    train_df, val_df, test_df, selected_features = split_and_select_features(merged_data, target_col)

    if not selected_features:
        print("Warning: No features selected with correlation > 0.1. Using all available numeric features from real-time data.")
        rt_sample = pd.read_excel(args.rt_data, nrows=1)
        selected_features = [col for col in rt_sample.select_dtypes(include=[np.number]).columns.tolist() if col != target_col]

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values

    svr_model = train_svr_model(X_train, y_train, X_val, y_val)
    pls_model = train_pls_model(X_train, y_train, X_val, y_val)
    lstm_model, lstm_scaler, lstm_seq_len, device = train_lstm_model(X_train, y_train, X_val, y_val)

    print("\nEvaluating on test set...")
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    # Evaluate SVR
    svr_preds = svr_model.predict(X_test)
    svr_rmse = root_mean_squared_error(y_test, svr_preds)
    print(f"SVR Test RMSE: {svr_rmse:.4f}")

    # Evaluate PLS
    pls_preds = pls_model.predict(X_test).flatten()
    pls_rmse = root_mean_squared_error(y_test, pls_preds)
    print(f"PLS Test RMSE: {pls_rmse:.4f}")

    # Evaluate LSTM
    X_test_scaled = lstm_scaler.transform(X_test)
    X_val_scaled = lstm_scaler.transform(X_val)

    # We need to prepend some validation data to get predictions for the first 'seq_length' elements of test set
    if len(X_val_scaled) >= lstm_seq_len:
        X_test_extended = np.vstack((X_val_scaled[-lstm_seq_len:], X_test_scaled))
    else:
        # Fallback if validation is too small (unlikely)
        X_test_extended = X_test_scaled

    X_test_w, _ = create_sliding_windows(X_test_extended, np.zeros(len(X_test_extended)), lstm_seq_len)

    lstm_preds = np.full(len(y_test), np.nan)
    if len(X_test_w) > 0:
        X_te_t = torch.tensor(X_test_w, dtype=torch.float32).to(device)
        with torch.no_grad():
            lstm_preds_t = lstm_model(X_te_t).cpu().numpy().flatten()

        # Calculate how many predictions we actually have vs expected
        # If we extended with val data correctly, len(X_test_w) should equal len(y_test)
        pred_len = min(len(lstm_preds_t), len(y_test))
        # Fill in the predictions from the end
        lstm_preds[-pred_len:] = lstm_preds_t[-pred_len:]

    valid_lstm_idx = ~np.isnan(lstm_preds)
    if valid_lstm_idx.sum() > 0:
        lstm_rmse = root_mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx])
        print(f"LSTM Test RMSE: {lstm_rmse:.4f}")
    else:
        print("LSTM Test RMSE: N/A (not enough data for sequence length)")

    print(f"\nSaving results to {args.output}...")

    results_df = pd.DataFrame({
        'Time': test_df[lab_time_col],
        'Actual': y_test,
        'SVR_Predict': svr_preds,
        'PLS_Predict': pls_preds,
        'LSTM_Predict': lstm_preds
    })

    with pd.ExcelWriter(args.output, engine='openpyxl') as writer:
        results_df.to_excel(writer, sheet_name='Test Predictions', index=False)

        metrics_df = pd.DataFrame({
            'Model': ['SVR', 'PLS', 'LSTM'],
            'Test RMSE': [
                svr_rmse,
                pls_rmse,
                lstm_rmse if valid_lstm_idx.sum() > 0 else np.nan
            ]
        })
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print("Pipeline completed successfully.")
