import argparse
import pandas as pd
import numpy as np

def find_time_column(df):
    """
    Finds the time column in a dataframe by checking datetime types or common names.
    """
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    time_names = ['time', 'date', '时间', 'datetime', 'timestamp']
    for col in df.columns:
        if str(col).lower() in time_names:
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except:
                pass

    return None

def load_and_align_data(lab_file, rt_file):
    """
    Loads laboratory and real-time data from excel files and aligns them based on time.
    """
    try:
        df_lab = pd.read_excel(lab_file)
        df_rt = pd.read_excel(rt_file)
    except Exception as e:
        print(f"Error loading Excel files: {e}")
        return None, None

    time_col_lab = find_time_column(df_lab)
    time_col_rt = find_time_column(df_rt)

    if not time_col_lab:
        print("Could not identify time column in laboratory data.")
        return None, None
    if not time_col_rt:
        print("Could not identify time column in real-time data.")
        return None, None

    # Sort by time for merge_asof
    df_lab = df_lab.sort_values(by=time_col_lab)
    df_rt = df_rt.sort_values(by=time_col_rt)

    # Drop rows with missing times
    df_lab = df_lab.dropna(subset=[time_col_lab])
    df_rt = df_rt.dropna(subset=[time_col_rt])

    # Align data using merge_asof
    # For each lab measurement, we find the closest real-time measurement
    # We rename the RT time col to match lab time col to perform merge_asof
    df_rt_renamed = df_rt.rename(columns={time_col_rt: time_col_lab})

    df_aligned = pd.merge_asof(
        df_lab,
        df_rt_renamed,
        on=time_col_lab,
        direction='nearest'
    )

    return df_aligned, time_col_lab

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

def select_features(df, target_col, time_col, threshold=0.1):
    """
    Selects features based on absolute correlation with the target column.
    Removes non-numeric columns and time columns.
    """
    print(f"Selecting features correlated with {target_col}...")

    # Identify numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if target_col not in numeric_cols:
        print(f"Error: Target column '{target_col}' must be numeric.")
        return None

    if time_col in numeric_cols:
        numeric_cols.remove(time_col)

    # Calculate correlations
    corr_matrix = df[numeric_cols].corr()
    target_corrs = corr_matrix[target_col].abs()

    # Select features above threshold (excluding the target itself)
    selected_features = target_corrs[target_corrs > threshold].index.tolist()
    if target_col in selected_features:
        selected_features.remove(target_col)

    print(f"Selected {len(selected_features)} features with correlation > {threshold}")
    return selected_features

def split_and_scale_data(df, features, target_col, time_col):
    """
    Chronologically splits data into 70% train, 15% validation, 15% test.
    Standardizes features and target.
    """
    # Sort by time just to be sure
    df = df.sort_values(by=time_col)

    n_total = len(df)
    n_train = int(n_total * 0.7)
    n_val = int(n_total * 0.15)

    train_df = df.iloc[:n_train]
    val_df = df.iloc[n_train:n_train+n_val]
    test_df = df.iloc[n_train+n_val:]

    X_train, y_train = train_df[features].values, train_df[target_col].values.reshape(-1, 1)
    X_val, y_val = val_df[features].values, val_df[target_col].values.reshape(-1, 1)
    X_test, y_test = test_df[features].values, test_df[target_col].values.reshape(-1, 1)

    # Scale features
    feature_scaler = StandardScaler()
    X_train_scaled = feature_scaler.fit_transform(X_train)
    X_val_scaled = feature_scaler.transform(X_val)
    X_test_scaled = feature_scaler.transform(X_test)

    # Scale target
    target_scaler = StandardScaler()
    y_train_scaled = target_scaler.fit_transform(y_train).flatten()
    y_val_scaled = target_scaler.transform(y_val).flatten()
    y_test_scaled = target_scaler.transform(y_test).flatten()

    print(f"Data split: Train ({len(X_train)}), Validation ({len(X_val)}), Test ({len(X_test)})")

    return (X_train_scaled, y_train_scaled), (X_val_scaled, y_val_scaled), (X_test_scaled, y_test_scaled, y_test.flatten()), feature_scaler, target_scaler, test_df[time_col].values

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
        out = self.fc(out[:, -1, :])
        return out

def train_optimize_lstm(X_train, y_train, X_val, y_val):
    print("Training and optimizing PyTorch LSTM...")

    # LSTM requires 3D input: (batch_size, seq_len, input_size)
    # We'll treat each row as a sequence of length 1 for simplicity in this soft sensor alignment,
    # as temporal dependencies are somewhat captured by chronological split,
    # but a true rolling window could be used for advanced features.
    X_train_t = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    X_val_t = torch.tensor(X_val, dtype=torch.float32).unsqueeze(1)
    y_val_t = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)

    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)

    input_size = X_train.shape[1]

    best_rmse = float('inf')
    best_model_state = None
    best_params = {}

    hidden_sizes = [16, 32]
    num_layers_list = [1, 2]
    lrs = [0.01, 0.001]
    epochs = 50

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    X_val_t = X_val_t.to(device)
    y_val_t = y_val_t.to(device)

    for hidden_size in hidden_sizes:
        for num_layers in num_layers_list:
            for lr in lrs:
                model = LSTMModel(input_size, hidden_size, num_layers).to(device)
                criterion = nn.MSELoss()
                optimizer = optim.Adam(model.parameters(), lr=lr)

                for epoch in range(epochs):
                    model.train()
                    for inputs, targets in train_loader:
                        inputs, targets = inputs.to(device), targets.to(device)

                        optimizer.zero_grad()
                        outputs = model(inputs)
                        loss = criterion(outputs, targets)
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
                        best_params = {'hidden_size': hidden_size, 'num_layers': num_layers, 'lr': lr}

    print(f"  Best LSTM Params: {best_params}, Val RMSE: {best_rmse:.4f}")

    # Reconstruct best model to return
    best_model = LSTMModel(input_size, best_params['hidden_size'], best_params['num_layers']).to(device)
    best_model.load_state_dict(best_model_state)
    best_model.eval()

    return best_model, device

def train_optimize_svr(X_train, y_train, X_val, y_val):
    print("Training and optimizing SVR...")
    best_rmse = float('inf')
    best_model = None
    best_params = {}

    C_values = [0.1, 1, 10, 100]
    epsilon_values = [0.01, 0.1, 0.2]

    for C in C_values:
        for epsilon in epsilon_values:
            model = SVR(C=C, epsilon=epsilon)
            model.fit(X_train, y_train)

            preds = model.predict(X_val)
            rmse = np.sqrt(mean_squared_error(y_val, preds))

            if rmse < best_rmse:
                best_rmse = rmse
                best_model = model
                best_params = {'C': C, 'epsilon': epsilon}

    print(f"  Best SVR Params: {best_params}, Val RMSE: {best_rmse:.4f}")
    return best_model

def train_optimize_pls(X_train, y_train, X_val, y_val):
    print("Training and optimizing PLS...")
    best_rmse = float('inf')
    best_model = None
    best_params = {}

    max_components = min(15, X_train.shape[1])
    n_components_values = list(range(1, max_components + 1))

    if not n_components_values:
        # Fallback if 0 components somehow
        n_components_values = [1]

    for n_components in n_components_values:
        model = PLSRegression(n_components=n_components)
        model.fit(X_train, y_train)

        preds = model.predict(X_val).flatten()
        rmse = np.sqrt(mean_squared_error(y_val, preds))

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model
            best_params = {'n_components': n_components}

    print(f"  Best PLS Params: {best_params}, Val RMSE: {best_rmse:.4f}")
    return best_model

def main():
    parser = argparse.ArgumentParser(description="Soft sensing ML pipeline for time-series data alignment and modeling.")
    parser.add_argument("lab_data", help="Path to the laboratory data Excel file")
    parser.add_argument("rt_data", help="Path to the real-time data Excel file")
    parser.add_argument("target_col", nargs="?", default=None, help="The target column to predict (optional)")
    parser.add_argument("-o", "--output", required=True, help="Path to the output Excel file for results")

    args = parser.parse_args()

    print(f"Loading and aligning data from {args.lab_data} and {args.rt_data}...")
    df_aligned, time_col = load_and_align_data(args.lab_data, args.rt_data)

    if df_aligned is None:
        print("Data alignment failed. Exiting.")
        return

    print(f"Successfully aligned data. Total aligned rows: {len(df_aligned)}")
    print(f"Time column used: {time_col}")

    if not args.target_col:
        # Try to infer target col as the last numeric column of lab data
        print("No target column specified. Inferring from laboratory data...")
        try:
            df_lab = pd.read_excel(args.lab_data)
            num_cols = df_lab.select_dtypes(include=[np.number]).columns
            if len(num_cols) > 0:
                args.target_col = num_cols[-1]
                print(f"Inferred target column: {args.target_col}")
            else:
                print("Could not infer target column. Please specify one.")
                return
        except Exception as e:
             print(f"Error inferring target: {e}")
             return

    # Drop missing target values
    df_aligned = df_aligned.dropna(subset=[args.target_col])

    if len(df_aligned) < 10:
        print("Not enough data rows after alignment and dropping missing targets. Need at least 10 rows.")
        return

    features = select_features(df_aligned, args.target_col, time_col)

    if not features:
        print("No features selected. Exiting.")
        return

    # Handle missing values in features (simple imputation with median for now)
    for col in features:
        df_aligned[col] = df_aligned[col].fillna(df_aligned[col].median())

    train_data, val_data, test_data, feature_scaler, target_scaler, test_times = split_and_scale_data(
        df_aligned, features, args.target_col, time_col
    )

    X_train, y_train = train_data
    X_val, y_val = val_data

    svr_model = train_optimize_svr(X_train, y_train, X_val, y_val)
    pls_model = train_optimize_pls(X_train, y_train, X_val, y_val)
    lstm_model, device = train_optimize_lstm(X_train, y_train, X_val, y_val)

    # Evaluation on Test Set
    print("\nEvaluating models on test set...")
    X_test, y_test_scaled, y_test_original = test_data

    # SVR
    svr_preds_scaled = svr_model.predict(X_test)
    svr_preds = target_scaler.inverse_transform(svr_preds_scaled.reshape(-1, 1)).flatten()
    svr_rmse = np.sqrt(mean_squared_error(y_test_original, svr_preds))
    print(f"SVR Test RMSE: {svr_rmse:.4f}")

    # PLS
    pls_preds_scaled = pls_model.predict(X_test).flatten()
    pls_preds = target_scaler.inverse_transform(pls_preds_scaled.reshape(-1, 1)).flatten()
    pls_rmse = np.sqrt(mean_squared_error(y_test_original, pls_preds))
    print(f"PLS Test RMSE: {pls_rmse:.4f}")

    # LSTM
    X_test_t = torch.tensor(X_test, dtype=torch.float32).unsqueeze(1).to(device)
    with torch.no_grad():
        lstm_preds_scaled = lstm_model(X_test_t).cpu().numpy().flatten()
    lstm_preds = target_scaler.inverse_transform(lstm_preds_scaled.reshape(-1, 1)).flatten()
    lstm_rmse = np.sqrt(mean_squared_error(y_test_original, lstm_preds))
    print(f"LSTM Test RMSE: {lstm_rmse:.4f}")

    # Export Results
    print(f"\nExporting results to {args.output}...")
    results_df = pd.DataFrame({
        time_col: test_times,
        f'True_{args.target_col}': y_test_original,
        'SVR_Pred': svr_preds,
        'PLS_Pred': pls_preds,
        'LSTM_Pred': lstm_preds
    })

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    try:
        with pd.ExcelWriter(args.output) as writer:
            results_df.to_excel(writer, sheet_name='Test_Predictions', index=False)
            metrics_df.to_excel(writer, sheet_name='Test_Metrics', index=False)
        print("Export complete.")
    except Exception as e:
        print(f"Error exporting to Excel: {e}")

if __name__ == "__main__":
    main()
