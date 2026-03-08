import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import root_mean_squared_error
import os

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def train_lstm(X_train, y_train, X_val, y_val, input_size):
    best_loss = float('inf')
    best_model = None
    best_params = {}

    X_train_t = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    X_val_t = torch.tensor(X_val, dtype=torch.float32).unsqueeze(1)
    y_val_t = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)

    for hidden_size in [16, 32, 64]:
        for lr in [0.01, 0.001]:
            model = LSTMModel(input_size, hidden_size)
            criterion = nn.MSELoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)

            for epoch in range(100):
                model.train()
                optimizer.zero_grad()
                outputs = model(X_train_t)
                loss = criterion(outputs, y_train_t)
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                val_outputs = model(X_val_t)
                val_loss = criterion(val_outputs, y_val_t).item()

            if val_loss < best_loss:
                best_loss = val_loss
                best_model = model
                best_params = {'hidden_size': hidden_size, 'learning_rate': lr}

    return best_model, best_params

def main():
    parser = argparse.ArgumentParser(description='Soft Sensing Pipeline')
    parser.add_argument('lab_data_file', help='Path to lab data Excel file')
    parser.add_argument('rt_data_file', help='Path to real-time data Excel file')
    parser.add_argument('target_col', help='Target column name in lab data')
    parser.add_argument('-o', '--output_file', required=True, help='Output Excel file path')
    args = parser.parse_args()

    # Load data
    print("Loading data...")
    lab_df = pd.read_excel(args.lab_data_file)
    rt_df = pd.read_excel(args.rt_data_file)

    # Find datetime column in both dataframes
    lab_time_col = lab_df.select_dtypes(include=['datetime64']).columns
    if len(lab_time_col) == 0:
        # Try to infer datetime, only considering string/object columns to avoid parsing IDs
        for col in lab_df.select_dtypes(include=['object', 'string']).columns:
            try:
                # We expect the parsing to succeed for at least a majority of values if it is indeed a datetime column
                parsed_col = pd.to_datetime(lab_df[col], errors='coerce')
                if parsed_col.notna().sum() > len(parsed_col) * 0.5:
                    lab_df[col] = parsed_col
                    lab_time_col = [col]
                    break
            except Exception:
                pass
    if len(lab_time_col) == 0:
        raise ValueError("No datetime column found in lab data")
    lab_time_col = lab_time_col[0]

    rt_time_col = rt_df.select_dtypes(include=['datetime64']).columns
    if len(rt_time_col) == 0:
        for col in rt_df.select_dtypes(include=['object', 'string']).columns:
            try:
                parsed_col = pd.to_datetime(rt_df[col], errors='coerce')
                if parsed_col.notna().sum() > len(parsed_col) * 0.5:
                    rt_df[col] = parsed_col
                    rt_time_col = [col]
                    break
            except Exception:
                pass
    if len(rt_time_col) == 0:
        raise ValueError("No datetime column found in real-time data")
    rt_time_col = rt_time_col[0]

    lab_df = lab_df.sort_values(by=lab_time_col).dropna(subset=[args.target_col])
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Ensure timestamps are matched as timezone naive or aware consistently
    if lab_df[lab_time_col].dt.tz is not None:
        lab_df[lab_time_col] = lab_df[lab_time_col].dt.tz_localize(None)
    if rt_df[rt_time_col].dt.tz is not None:
        rt_df[rt_time_col] = rt_df[rt_time_col].dt.tz_localize(None)

    # Data Alignment using merge_asof
    print("Aligning data...")
    aligned_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='nearest')

    # Drop time columns for feature selection
    features_df = aligned_df.drop(columns=[lab_time_col, rt_time_col, args.target_col], errors='ignore')

    # Feature Selection based on correlation
    print("Selecting features...")
    numeric_features = features_df.select_dtypes(include=[np.number])
    correlations = numeric_features.corrwith(aligned_df[args.target_col]).abs()
    selected_features = correlations.sort_values(ascending=False).head(10).index.tolist()
    print(f"Selected features: {selected_features}")

    X = features_df[selected_features].values
    y = aligned_df[args.target_col].values

    # Handle NaNs if any
    mask = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
    X = X[mask]
    y = y[mask]

    # Data Splitting (Chronological)
    print("Splitting data...")
    n_samples = len(X)
    train_end = int(n_samples * 0.7)
    val_end = int(n_samples * 0.85)

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    scaler_X = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_val_scaled = scaler_X.transform(X_val)
    X_test_scaled = scaler_X.transform(X_test)

    # Combining train and val for GridSearchCV models
    X_train_val = np.vstack((X_train_scaled, X_val_scaled))
    y_train_val = np.concatenate((y_train, y_val))

    results = {'True Values': y_test}
    metrics = {}

    # PLS
    print("Training PLS...")
    pls_params = {'n_components': range(1, min(len(selected_features) + 1, 10))}
    pls_grid = GridSearchCV(PLSRegression(), pls_params, cv=3, scoring='neg_root_mean_squared_error')
    pls_grid.fit(X_train_val, y_train_val)
    pls_pred = pls_grid.predict(X_test_scaled).flatten()
    results['PLS Predictions'] = pls_pred
    metrics['PLS'] = root_mean_squared_error(y_test, pls_pred)

    # SVR
    print("Training SVR...")
    svr_params = {'C': [0.1, 1, 10], 'gamma': ['scale', 'auto'], 'epsilon': [0.01, 0.1, 0.2]}
    svr_grid = GridSearchCV(SVR(), svr_params, cv=3, scoring='neg_root_mean_squared_error')
    svr_grid.fit(X_train_val, y_train_val)
    svr_pred = svr_grid.predict(X_test_scaled)
    results['SVR Predictions'] = svr_pred
    metrics['SVR'] = root_mean_squared_error(y_test, svr_pred)

    # LSTM
    print("Training LSTM...")
    best_lstm, best_lstm_params = train_lstm(X_train_scaled, y_train, X_val_scaled, y_val, len(selected_features))
    best_lstm.eval()
    with torch.no_grad():
        X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32).unsqueeze(1)
        lstm_pred = best_lstm(X_test_t).numpy().flatten()
    results['LSTM Predictions'] = lstm_pred
    metrics['LSTM'] = root_mean_squared_error(y_test, lstm_pred)

    # Save to Excel
    print(f"Saving results to {args.output_file}...")
    with pd.ExcelWriter(args.output_file) as writer:
        pd.DataFrame(results).to_excel(writer, sheet_name='Predictions', index=False)
        pd.DataFrame(list(metrics.items()), columns=['Model', 'RMSE']).to_excel(writer, sheet_name='Metrics', index=False)

    print("Pipeline completed successfully.")

if __name__ == "__main__":
    main()
