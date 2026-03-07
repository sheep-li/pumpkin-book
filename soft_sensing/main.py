import argparse
import pandas as pd
import numpy as np
import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import ParameterGrid

def align_data(lab_df, rt_df):
    """
    Aligns laboratory data with real-time data based on timestamps.
    Assumes the first column of both dataframes is the timestamp column.
    """
    lab_time_col = lab_df.columns[0]
    rt_time_col = rt_df.columns[0]

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort by time
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Use merge_asof to align. For each lab data point, find the closest real-time data point
    # backwards in time (or nearest, depending on standard practice, but backward/nearest is common)
    aligned_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='nearest')

    # Drop the real-time timestamp column if it's different and no longer needed
    if lab_time_col != rt_time_col:
        aligned_df = aligned_df.drop(columns=[rt_time_col])

    # Optionally drop rows with NaN if alignment failed for some
    aligned_df = aligned_df.dropna()

    return aligned_df, lab_time_col

def select_features(df, target_col, time_col, threshold=0.1):
    """
    Selects features based on their Pearson correlation with the target column.
    """
    # Only calculate correlation for numeric columns
    numeric_df = df.select_dtypes(include=['number'])

    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column '{target_col}' not found or is not numeric.")

    correlations = numeric_df.corr()[target_col].abs()

    # Drop the target column itself from the selection pool
    correlations = correlations.drop(target_col)

    # Select features with correlation above the threshold
    selected_features = correlations[correlations >= threshold].index.tolist()

    print(f"Selected features based on correlation (>= {threshold}): {selected_features}")

    # Return dataframe with only time_col, selected features, and target_col
    cols_to_keep = [time_col] + selected_features + [target_col]
    # Ensure no duplicates in cols_to_keep just in case
    cols_to_keep = list(dict.fromkeys(cols_to_keep))

    return df[cols_to_keep], selected_features

def split_data(df, target_col, time_col, train_ratio=0.7, val_ratio=0.15):
    """
    Chronologically splits data into train, validation, and test sets.
    """
    df = df.sort_values(by=time_col)

    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    print(f"Data split - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    return train_df, val_df, test_df

def train_svr(X_train, y_train, X_val, y_val):
    print("Training and optimizing SVR...")
    param_grid = {
        'C': [0.1, 1, 10],
        'gamma': ['scale', 'auto', 0.1, 0.01],
        'kernel': ['rbf']
    }

    best_model = None
    best_rmse = float('inf')
    best_params = None

    for params in ParameterGrid(param_grid):
        model = SVR(**params)
        model.fit(X_train, y_train)

        preds = model.predict(X_val)
        rmse = np.sqrt(mean_squared_error(y_val, preds))

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model
            best_params = params

    print(f"Best SVR params: {best_params}, Val RMSE: {best_rmse}")
    return best_model

def train_pls(X_train, y_train, X_val, y_val):
    print("Training and optimizing PLS...")
    max_comp = min(X_train.shape[1], 10)
    if max_comp < 1:
        max_comp = 1

    param_grid = {
        'n_components': range(1, max_comp + 1)
    }

    best_model = None
    best_rmse = float('inf')
    best_params = None

    for params in ParameterGrid(param_grid):
        model = PLSRegression(**params)
        model.fit(X_train, y_train)

        preds = model.predict(X_val)
        rmse = np.sqrt(mean_squared_error(y_val, preds))

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model
            best_params = params

    print(f"Best PLS params: {best_params}, Val RMSE: {best_rmse}")
    return best_model

class SimpleLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(SimpleLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def train_lstm(X_train, y_train, X_val, y_val, input_size):
    print("Training and optimizing LSTM...")
    # Reshape for LSTM: (batch_size, seq_len, input_size)
    # We treat each row as a sequence of length 1 for simplicity in this basic setup
    X_train_t = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    X_val_t = torch.tensor(X_val, dtype=torch.float32).unsqueeze(1)
    y_val_t = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)

    param_grid = {
        'hidden_size': [16, 32],
        'lr': [0.01, 0.001],
        'epochs': [50, 100]
    }

    best_model = None
    best_rmse = float('inf')
    best_params = None

    criterion = nn.MSELoss()

    for params in ParameterGrid(param_grid):
        model = SimpleLSTM(input_size, params['hidden_size'])
        optimizer = optim.Adam(model.parameters(), lr=params['lr'])

        for epoch in range(params['epochs']):
            model.train()
            optimizer.zero_grad()
            outputs = model(X_train_t)
            loss = criterion(outputs, y_train_t)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_preds = model(X_val_t)
            val_loss = criterion(val_preds, y_val_t)
            rmse = np.sqrt(val_loss.item())

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model
            best_params = params

    print(f"Best LSTM params: {best_params}, Val RMSE: {best_rmse}")
    return best_model

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Pipeline")
    parser.add_argument("lab_data", help="Path to the laboratory data Excel file")
    parser.add_argument("rt_data", help="Path to the real-time data Excel file")
    parser.add_argument("target_col", help="Name of the target column in the lab data")
    parser.add_argument("-o", "--output", default="output.xlsx", help="Path to the output Excel file")

    args = parser.parse_args()

    print(f"Loading lab data from {args.lab_data}...")
    try:
        lab_df = pd.read_excel(args.lab_data)
    except Exception as e:
        print(f"Error loading lab data: {e}")
        sys.exit(1)

    print(f"Loading real-time data from {args.rt_data}...")
    try:
        rt_df = pd.read_excel(args.rt_data)
    except Exception as e:
        print(f"Error loading real-time data: {e}")
        sys.exit(1)

    print("Aligning data...")
    aligned_df, time_col = align_data(lab_df, rt_df)

    print(f"Selecting features for target '{args.target_col}'...")
    try:
        selected_df, features = select_features(aligned_df, args.target_col, time_col)
    except ValueError as e:
        print(f"Error selecting features: {e}")
        sys.exit(1)

    print("Splitting data into train/val/test...")
    train_df, val_df, test_df = split_data(selected_df, args.target_col, time_col)

    # Prepare data arrays
    X_train = train_df[features].values
    y_train = train_df[args.target_col].values
    X_val = val_df[features].values
    y_val = val_df[args.target_col].values
    X_test = test_df[features].values
    y_test = test_df[args.target_col].values

    # Scale features
    scaler_X = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_val_scaled = scaler_X.transform(X_val)
    X_test_scaled = scaler_X.transform(X_test)

    scaler_y = StandardScaler()
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
    y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1)).ravel()

    # Train SVR
    svr_model = train_svr(X_train_scaled, y_train_scaled, X_val_scaled, y_val_scaled)

    # Train PLS
    pls_model = train_pls(X_train_scaled, y_train_scaled, X_val_scaled, y_val_scaled)

    # Train LSTM
    lstm_model = train_lstm(X_train_scaled, y_train_scaled, X_val_scaled, y_val_scaled, input_size=len(features))

    # Evaluate models on the test set
    print("Evaluating models on test set...")

    # SVR Predictions
    svr_preds_scaled = svr_model.predict(X_test_scaled)
    svr_preds = scaler_y.inverse_transform(svr_preds_scaled.reshape(-1, 1)).ravel()
    svr_rmse = np.sqrt(mean_squared_error(y_test, svr_preds))
    print(f"Test RMSE - SVR: {svr_rmse}")

    # PLS Predictions
    pls_preds_scaled = pls_model.predict(X_test_scaled)
    pls_preds = scaler_y.inverse_transform(pls_preds_scaled.reshape(-1, 1)).ravel()
    pls_rmse = np.sqrt(mean_squared_error(y_test, pls_preds))
    print(f"Test RMSE - PLS: {pls_rmse}")

    # LSTM Predictions
    lstm_model.eval()
    with torch.no_grad():
        X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32).unsqueeze(1)
        lstm_preds_scaled = lstm_model(X_test_t).numpy()
    lstm_preds = scaler_y.inverse_transform(lstm_preds_scaled.reshape(-1, 1)).ravel()
    lstm_rmse = np.sqrt(mean_squared_error(y_test, lstm_preds))
    print(f"Test RMSE - LSTM: {lstm_rmse}")

    # Prepare output DataFrames
    results_df = test_df.copy()
    results_df['SVR_Prediction'] = svr_preds
    results_df['PLS_Prediction'] = pls_preds
    results_df['LSTM_Prediction'] = lstm_preds

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    # Write to Excel
    print(f"Writing results to {args.output}...")
    try:
        with pd.ExcelWriter(args.output, engine='openpyxl') as writer:
            results_df.to_excel(writer, sheet_name='Test_Predictions', index=False)
            metrics_df.to_excel(writer, sheet_name='Test_Metrics', index=False)
        print("Done!")
    except Exception as e:
        print(f"Error writing to output file: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
