import pandas as pd
import numpy as np
import argparse
import os
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import PredefinedSplit, GridSearchCV
from sklearn.metrics import root_mean_squared_error
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

def detect_time_column(df):
    """
    Detect the time column in a dataframe based on column names and datatypes.
    Common headers: 'time', 'date', '时间', '日期', 'timestamp', 'datetime'
    """
    time_keywords = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']

    # Check for datetime datatypes first
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check for keywords in column names
    for col in df.columns:
        if any(keyword in str(col).lower() for keyword in time_keywords):
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except (ValueError, TypeError):
                continue

    raise ValueError("Could not automatically detect a time column. Please ensure one exists with a recognizable name or datetime format.")

def load_and_align_data(lab_path, rt_path):
    """
    Load laboratory and real-time data from excel files and align them using
    pandas.merge_asof with direction='nearest'.
    """
    # Load data
    lab_df = pd.read_excel(lab_path)
    rt_df = pd.read_excel(rt_path)

    # Detect time columns
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    # Rename time columns to a common name for merging
    lab_df = lab_df.rename(columns={lab_time_col: 'timestamp'})
    rt_df = rt_df.rename(columns={rt_time_col: 'timestamp'})

    # Sort by timestamp, required for merge_asof
    lab_df = lab_df.sort_values('timestamp')
    rt_df = rt_df.sort_values('timestamp')

    # Drop rows with NaNs in timestamp just in case
    lab_df = lab_df.dropna(subset=['timestamp'])
    rt_df = rt_df.dropna(subset=['timestamp'])

    # Merge asof
    # Usually, lab data is less frequent, so we want to align rt_df to lab_df
    aligned_df = pd.merge_asof(lab_df, rt_df, on='timestamp', direction='nearest')

    return aligned_df

def select_features(df, target_col, threshold=0.1):
    """
    Select features based on their correlation with the target variable.
    """
    # Exclude timestamp if it's there
    numeric_df = df.select_dtypes(include=[np.number])

    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column '{target_col}' must be numeric.")

    correlations = numeric_df.corrwith(numeric_df[target_col])

    # Filter highly correlated features, excluding the target itself
    selected_features = correlations[abs(correlations) > threshold].index.tolist()

    if target_col in selected_features:
        selected_features.remove(target_col)

    return selected_features

def split_data(df, selected_features, target_col):
    """
    Sequentially split data into 70% train, 15% val, 15% test.
    """
    # Ensure sequential by sorting, just in case
    if 'timestamp' in df.columns:
        df = df.sort_values('timestamp')

    n = len(df)
    train_end = int(0.7 * n)
    val_end = int(0.85 * n)

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values

    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values

    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    # Return split data and test dataframe for result exporting later
    return (X_train, y_train, X_val, y_val, X_test, y_test), test_df

def train_and_optimize_svr_pls(data):
    """
    Train and optimize SVR and PLS models using GridSearchCV on the validation set.
    """
    X_train, y_train, X_val, y_val, X_test, y_test = data

    # Scale data
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    # Fit scaler on train, transform train, val, and test
    X_train_scaled = scaler_X.fit_transform(X_train)
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()

    X_val_scaled = scaler_X.transform(X_val)
    y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1)).ravel()

    X_test_scaled = scaler_X.transform(X_test)
    y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).ravel()

    # Create combined train and val set for GridSearchCV
    X_train_val = np.vstack((X_train_scaled, X_val_scaled))
    y_train_val = np.concatenate((y_train_scaled, y_val_scaled))

    # Create PredefinedSplit to strictly use validation set for hyperparameter tuning
    # -1 means training set, 0 means validation set
    test_fold = np.concatenate((np.full(len(X_train_scaled), -1), np.zeros(len(X_val_scaled))))
    ps = PredefinedSplit(test_fold)

    results = {}

    # Train SVR
    print("Training and optimizing SVR...")
    svr = SVR()
    svr_params = {
        'C': [0.1, 1, 10, 100],
        'gamma': ['scale', 'auto', 0.01, 0.1, 1],
        'epsilon': [0.01, 0.1, 1]
    }

    svr_grid = GridSearchCV(svr, svr_params, cv=ps, scoring='neg_root_mean_squared_error', n_jobs=-1)
    svr_grid.fit(X_train_val, y_train_val)

    best_svr = svr_grid.best_estimator_

    # Test SVR
    svr_pred_scaled = best_svr.predict(X_test_scaled)
    svr_pred = scaler_y.inverse_transform(svr_pred_scaled.reshape(-1, 1)).ravel()

    # Evaluate SVR
    svr_rmse = root_mean_squared_error(y_test, svr_pred)
    results['SVR'] = {'predictions': svr_pred, 'rmse': svr_rmse}
    print(f"SVR Test RMSE: {svr_rmse:.4f}")

    # Train PLS
    print("Training and optimizing PLS...")
    pls = PLSRegression()

    # n_components must be <= number of features
    max_components = min(10, X_train_val.shape[1])
    pls_params = {
        'n_components': range(1, max_components + 1)
    }

    pls_grid = GridSearchCV(pls, pls_params, cv=ps, scoring='neg_root_mean_squared_error', n_jobs=-1)
    pls_grid.fit(X_train_val, y_train_val)

    best_pls = pls_grid.best_estimator_

    # Test PLS
    pls_pred_scaled = best_pls.predict(X_test_scaled).ravel()
    pls_pred = scaler_y.inverse_transform(pls_pred_scaled.reshape(-1, 1)).ravel()

    # Evaluate PLS
    pls_rmse = root_mean_squared_error(y_test, pls_pred)
    results['PLS'] = {'predictions': pls_pred, 'rmse': pls_rmse}
    print(f"PLS Test RMSE: {pls_rmse:.4f}")

    return results

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Pipeline")
    parser.add_argument("lab_data", help="Path to the laboratory data .xlsx file")
    parser.add_argument("rt_data", help="Path to the real-time data .xlsx file")
    parser.add_argument("target_col", help="Name of the target column in the data")
    parser.add_argument("-o", "--output", required=True, help="Path for the output .xlsx file")

    args = parser.parse_args()

    if not os.path.exists(args.lab_data):
        print(f"Error: Laboratory data file not found at {args.lab_data}")
        return

    if not os.path.exists(args.rt_data):
        print(f"Error: Real-time data file not found at {args.rt_data}")
        return

    try:
        print("Loading and aligning data...")
        aligned_df = load_and_align_data(args.lab_data, args.rt_data)
        print(f"Data aligned successfully. Total rows: {len(aligned_df)}")

        print("Selecting features...")
        selected_features = select_features(aligned_df, args.target_col)
        print(f"Selected {len(selected_features)} features.")

        if len(selected_features) == 0:
            print("No features selected (all correlations below threshold). Exiting.")
            return

        print("Splitting data...")
        data, test_df = split_data(aligned_df, selected_features, args.target_col)

        # Dictionary to store results
        results = train_and_optimize_svr_pls(data)

        # Add LSTM results
        results = train_and_optimize_lstm(data, results)

        # Prepare output dataframe
        out_df = test_df.copy()
        out_df = out_df.reset_index(drop=True)

        # Determine the length of predictions (LSTM drops the first seq_length rows)
        min_len = len(out_df)
        for model_name, model_results in results.items():
            min_len = min(min_len, len(model_results['predictions']))

        out_df = out_df.iloc[-min_len:].copy()
        out_df = out_df.reset_index(drop=True)

        for model_name, model_results in results.items():
            preds = model_results['predictions']
            # If preds is shorter than min_len (shouldn't happen with the logic above, but safe guard)
            preds = preds[-min_len:]
            col_name = f"{model_name}_Prediction"
            out_df[col_name] = preds

        # Create a metrics dataframe
        metrics_data = [{'Model': k, 'RMSE': v['rmse']} for k, v in results.items()]
        metrics_df = pd.DataFrame(metrics_data)

        print(f"Saving results to {args.output}...")
        with pd.ExcelWriter(args.output, engine='openpyxl') as writer:
            out_df.to_excel(writer, sheet_name='Test_Predictions', index=False)
            metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

        print("Pipeline complete.")

    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"An error occurred: {e}")

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size=1):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        # Take the output of the last time step
        out = self.fc(out[:, -1, :])
        return out

def create_sequences(X, y, seq_length):
    xs = []
    ys = []
    for i in range(len(X) - seq_length):
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length])
    return np.array(xs), np.array(ys)

def train_and_optimize_lstm(data, results, seq_length=10):
    """
    Train and optimize a PyTorch LSTM model.
    """
    print("Training and optimizing LSTM...")
    X_train, y_train, X_val, y_val, X_test, y_test = data

    # Scale data
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train_scaled = scaler_X.fit_transform(X_train)
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()

    X_val_scaled = scaler_X.transform(X_val)
    y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1)).ravel()

    X_test_scaled = scaler_X.transform(X_test)
    y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).ravel()

    # Create sequences
    X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train_scaled, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val_scaled, seq_length)

    # For testing, we need to append the last seq_length points of val to test
    X_test_extended = np.vstack((X_val_scaled[-seq_length:], X_test_scaled))
    # We also need to extend y_test_scaled to match length for sequence generation
    # Even though we don't strictly need y_test_seq for predicting, create_sequences expects it
    y_test_extended = np.concatenate((y_val_scaled[-seq_length:], y_test_scaled))
    X_test_seq, y_test_seq = create_sequences(X_test_extended, y_test_extended, seq_length)

    # Convert to PyTorch tensors
    X_train_t = torch.tensor(X_train_seq, dtype=torch.float32)
    y_train_t = torch.tensor(y_train_seq, dtype=torch.float32).view(-1, 1)

    X_val_t = torch.tensor(X_val_seq, dtype=torch.float32)
    y_val_t = torch.tensor(y_val_seq, dtype=torch.float32).view(-1, 1)

    X_test_t = torch.tensor(X_test_seq, dtype=torch.float32)

    # DataLoaders
    train_data = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)

    input_size = X_train_t.shape[2]

    # Hyperparameter grid
    hidden_sizes = [32, 64]
    num_layers_list = [1, 2]
    lrs = [0.01, 0.001]

    best_val_loss = float('inf')
    best_model_state = None
    best_params = {}

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    epochs = 50

    for hidden_size in hidden_sizes:
        for num_layers in num_layers_list:
            for lr in lrs:
                model = LSTMModel(input_size, hidden_size, num_layers).to(device)
                criterion = nn.MSELoss()
                optimizer = torch.optim.Adam(model.parameters(), lr=lr)

                model.train()
                for epoch in range(epochs):
                    for batch_X, batch_y in train_loader:
                        batch_X, batch_y = batch_X.to(device), batch_y.to(device)

                        outputs = model(batch_X)
                        loss = criterion(outputs, batch_y)

                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()

                # Validation
                model.eval()
                with torch.no_grad():
                    val_outputs = model(X_val_t.to(device))
                    val_loss = criterion(val_outputs, y_val_t.to(device)).item()

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_model_state = model.state_dict()
                    best_params = {'hidden_size': hidden_size, 'num_layers': num_layers, 'lr': lr}

    # Evaluate best model
    best_model = LSTMModel(input_size, best_params['hidden_size'], best_params['num_layers']).to(device)
    best_model.load_state_dict(best_model_state)
    best_model.eval()

    with torch.no_grad():
        test_outputs_scaled = best_model(X_test_t.to(device)).cpu().numpy()

    test_outputs = scaler_y.inverse_transform(test_outputs_scaled).ravel()

    # Evaluate LSTM
    lstm_rmse = root_mean_squared_error(y_test_seq, test_outputs_scaled) # Compare scaled first to check if nan
    lstm_rmse_unscaled = root_mean_squared_error(y_test, test_outputs)

    results['LSTM'] = {'predictions': test_outputs, 'rmse': lstm_rmse_unscaled}
    print(f"LSTM Test RMSE: {lstm_rmse_unscaled:.4f}")

    return results

if __name__ == "__main__":
    main()
