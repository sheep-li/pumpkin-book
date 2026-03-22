import argparse
import pandas as pd
import sys
import logging
import copy
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def detect_time_column(df, filename=""):
    """
    Detect the time column in a DataFrame based on common names or datetime dtype.
    """
    common_names = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']

    # 1. Check if any column is already datetime type
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            logging.info(f"Detected datetime column '{col}' in {filename}.")
            return col

    # 2. Check column names (case-insensitive)
    for col in df.columns:
        if str(col).lower() in common_names:
            try:
                df[col] = pd.to_datetime(df[col])
                logging.info(f"Successfully converted column '{col}' to datetime in {filename}.")
                return col
            except Exception as e:
                logging.warning(f"Column '{col}' matches common time name but could not be parsed as datetime: {e}")

    # 3. Attempt to parse first column as a fallback if nothing else works
    first_col = df.columns[0]
    try:
        df[first_col] = pd.to_datetime(df[first_col])
        logging.info(f"Fallback: Parsed first column '{first_col}' as datetime in {filename}.")
        return first_col
    except Exception:
        pass

    raise ValueError(f"Could not automatically detect a time column in {filename}. "
                     f"Please ensure it contains a column named one of: {common_names} or has datetime format.")

def load_data(lab_file, rt_file):
    """
    Load laboratory and real-time data from excel files and find their time columns.
    """
    try:
        lab_df = pd.read_excel(lab_file)
        rt_df = pd.read_excel(rt_file)
    except Exception as e:
        logging.error(f"Error reading Excel files: {e}")
        sys.exit(1)

    lab_time_col = detect_time_column(lab_df, "laboratory data")
    rt_time_col = detect_time_column(rt_df, "real-time data")

    # Sort both dataframes by their respective time columns (required for merge_asof)
    lab_df = lab_df.sort_values(by=lab_time_col).reset_index(drop=True)
    rt_df = rt_df.sort_values(by=rt_time_col).reset_index(drop=True)

    return lab_df, rt_df, lab_time_col, rt_time_col

def align_data(lab_df, rt_df, lab_time_col, rt_time_col):
    """
    Align the sparse laboratory data with frequent real-time data using merge_asof
    """
    # Ensure they are sorted and use direction='nearest'
    aligned_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='nearest'
    )
    logging.info(f"Aligned Data Shape: {aligned_df.shape}")
    return aligned_df

def feature_selection(df, target_col):
    """
    Filter to numeric columns and compute Pearson correlation against the target variable.
    """
    # Filter to numeric columns
    numeric_df = df.select_dtypes(include=['number'])
    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column '{target_col}' must be numeric.")

    # Calculate Pearson correlation
    correlations = numeric_df.corr()[target_col].drop(target_col)

    # Select features based on correlation (could add threshold logic later)
    # Filter features with an absolute correlation greater than 0.1
    logging.info("Pearson Correlations with Target:")
    logging.info(f"\n{correlations.sort_values(ascending=False)}")

    # Filter features based on a threshold
    selected_features = correlations[correlations.abs() > 0.1].index.tolist()

    if len(selected_features) == 0:
        logging.warning("No features met the correlation threshold (>0.1). Falling back to top 3 correlated features.")
        selected_features = correlations.abs().sort_values(ascending=False).head(3).index.tolist()

    return selected_features

def split_data(df, target_col, features):
    """
    Sequentially split the data into 70% training, 15% validation, and 15% testing sets.
    """
    X = df[features].values
    y = df[target_col].values

    n_samples = len(X)
    train_end = int(n_samples * 0.7)
    val_end = int(n_samples * 0.85)

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    logging.info(f"Data Split - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)

def train_optimize_svr(X_train, y_train, X_val, y_val):
    logging.info("Optimizing SVR...")
    best_model = None
    best_rmse = float('inf')
    best_params = {}

    # Simple grid search over C and epsilon
    for C in [0.1, 1, 10, 100]:
        for epsilon in [0.01, 0.1, 0.2, 0.5]:
            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('svr', SVR(C=C, epsilon=epsilon))
            ])
            pipeline.fit(X_train, y_train)
            preds = pipeline.predict(X_val)
            rmse = np.sqrt(mean_squared_error(y_val, preds))

            if rmse < best_rmse:
                best_rmse = rmse
                best_model = pipeline
                best_params = {'C': C, 'epsilon': epsilon}

    logging.info(f"Best SVR params: {best_params}, Val RMSE: {best_rmse:.4f}")
    return best_model

def train_optimize_pls(X_train, y_train, X_val, y_val):
    logging.info("Optimizing PLS...")
    best_model = None
    best_rmse = float('inf')
    best_params = {}

    max_components = min(X_train.shape[1], X_train.shape[0], 10)
    if max_components < 1:
        max_components = 1

    for n_comp in range(1, max_components + 1):
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('pls', PLSRegression(n_components=n_comp))
        ])
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_val)
        rmse = np.sqrt(mean_squared_error(y_val, preds))

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = pipeline
            best_params = {'n_components': n_comp}

    logging.info(f"Best PLS params: {best_params}, Val RMSE: {best_rmse:.4f}")
    return best_model

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def train_optimize_lstm(X_train, y_train, X_val, y_val):
    logging.info("Optimizing LSTM...")
    # Reshape for LSTM: [samples, time steps, features]
    # Here we treat each row as 1 time step since it's aligned data,
    # but normally sequence models use a window.
    X_train_seq = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    X_val_seq = torch.tensor(X_val, dtype=torch.float32).unsqueeze(1)
    y_val_tensor = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)

    train_dataset = TensorDataset(X_train_seq, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

    input_size = X_train.shape[1]

    best_overall_model = None
    best_overall_rmse = float('inf')
    best_params = {}

    # Scale data before creating tensors to maintain consistency with SVR/PLS
    # For simplicity, we just optimize hidden_size here
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    X_train_seq = torch.tensor(X_train_scaled, dtype=torch.float32).unsqueeze(1)
    X_val_seq = torch.tensor(X_val_scaled, dtype=torch.float32).unsqueeze(1)
    train_dataset = TensorDataset(X_train_seq, y_train_tensor)

    for hidden_size in [8, 16, 32]:
        model = LSTMModel(input_size, hidden_size)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.01)
        train_loader_local = DataLoader(train_dataset, batch_size=16, shuffle=True)

        best_local_rmse = float('inf')
        best_local_state = None
        patience = 10
        patience_counter = 0

        # Training loop with early stopping
        for epoch in range(100):
            model.train()
            for batch_X, batch_y in train_loader_local:
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()

            # Validation
            model.eval()
            with torch.no_grad():
                val_outputs = model(X_val_seq)
                val_rmse = torch.sqrt(criterion(val_outputs, y_val_tensor)).item()

            if val_rmse < best_local_rmse:
                best_local_rmse = val_rmse
                best_local_state = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                break

        if best_local_rmse < best_overall_rmse:
            best_overall_rmse = best_local_rmse
            # Reconstruct best model
            best_overall_model = LSTMModel(input_size, hidden_size)
            best_overall_model.load_state_dict(best_local_state)
            best_params = {'hidden_size': hidden_size}

    logging.info(f"Best LSTM params: {best_params}, Val RMSE: {best_overall_rmse:.4f}")

    # Create a wrapper class to mimic scikit-learn interface
    class LSTMWrapper:
        def __init__(self, model, scaler):
            self.model = model
            self.scaler = scaler
            self.model.eval()

        def predict(self, X):
            X_scaled = self.scaler.transform(X)
            X_seq = torch.tensor(X_scaled, dtype=torch.float32).unsqueeze(1)
            with torch.no_grad():
                preds = self.model(X_seq).numpy()
            # Ensure it is at least 1D
            if preds.ndim == 0:
                preds = np.array([preds])
            elif preds.ndim > 1:
                preds = preds.squeeze()
                if preds.ndim == 0:
                    preds = np.array([preds])
            return preds

    return LSTMWrapper(best_overall_model, scaler)

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Data Alignment and Modeling Pipeline")
    parser.add_argument("lab_data_file", help="Path to the laboratory data file (.xlsx)")
    parser.add_argument("rt_data_file", help="Path to the real-time data file (.xlsx)")
    parser.add_argument("target_col", nargs="?", default="target", help="Name of the target column in the lab data")
    parser.add_argument("-o", "--output", dest="output_file", required=True, help="Path to output test results file (.xlsx)")

    args = parser.parse_args()

    logging.info(f"Laboratory Data File: {args.lab_data_file}")
    logging.info(f"Real-Time Data File: {args.rt_data_file}")
    logging.info(f"Target Column: {args.target_col}")
    logging.info(f"Output File: {args.output_file}")

    # Load data
    lab_df, rt_df, lab_time_col, rt_time_col = load_data(args.lab_data_file, args.rt_data_file)

    logging.info(f"Lab Data Shape: {lab_df.shape}")
    logging.info(f"Real-Time Data Shape: {rt_df.shape}")

    # Align Data
    aligned_df = align_data(lab_df, rt_df, lab_time_col, rt_time_col)

    # Feature Selection
    try:
        selected_features = feature_selection(aligned_df, args.target_col)
        logging.info(f"Selected {len(selected_features)} features for modeling.")
    except Exception as e:
        logging.error(f"Feature Selection failed: {e}")
        sys.exit(1)

    # Data Splitting
    if len(aligned_df) < 3:
        logging.error("Not enough data samples for train/val/test split. Need at least 3 samples.")
        sys.exit(1)

    splits = split_data(aligned_df, args.target_col, selected_features)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = splits

    # Check if sets are empty
    if len(X_train) == 0 or len(X_val) == 0 or len(X_test) == 0:
        logging.error(f"One of the splits is empty. Ensure enough data is provided. Train:{len(X_train)} Val:{len(X_val)} Test:{len(X_test)}")
        sys.exit(1)

    # Train and Optimize Models
    svr_model = train_optimize_svr(X_train, y_train, X_val, y_val)
    pls_model = train_optimize_pls(X_train, y_train, X_val, y_val)
    lstm_model = train_optimize_lstm(X_train, y_train, X_val, y_val)

    # Evaluation
    logging.info("Evaluating models on Test Set...")
    svr_preds = svr_model.predict(X_test)
    pls_preds = pls_model.predict(X_test).flatten()
    lstm_preds = lstm_model.predict(X_test)

    svr_rmse = np.sqrt(mean_squared_error(y_test, svr_preds))
    pls_rmse = np.sqrt(mean_squared_error(y_test, pls_preds))
    lstm_rmse = np.sqrt(mean_squared_error(y_test, lstm_preds))

    logging.info(f"Test RMSE - SVR: {svr_rmse:.4f}, PLS: {pls_rmse:.4f}, LSTM: {lstm_rmse:.4f}")

    # Export Results
    results_df = pd.DataFrame({
        'True_Value': y_test,
        'SVR_Prediction': svr_preds,
        'PLS_Prediction': pls_preds,
        'LSTM_Prediction': lstm_preds
    })

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    try:
        with pd.ExcelWriter(args.output_file) as writer:
            results_df.to_excel(writer, sheet_name='Predictions', index=False)
            metrics_df.to_excel(writer, sheet_name='Metrics', index=False)
        logging.info(f"Successfully saved test results to {args.output_file}")
    except Exception as e:
        logging.error(f"Failed to save results: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
