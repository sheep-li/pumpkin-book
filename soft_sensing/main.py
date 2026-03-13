import argparse
import pandas as pd
import numpy as np
import sys
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import ParameterGrid
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

def parse_arguments():
    parser = argparse.ArgumentParser(description="Process and align laboratory and real-time data from Excel files.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data Excel file (.xlsx)")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file (.xlsx)")
    parser.add_argument("target_col", nargs="?", default="target", help="Name of the target column in laboratory data (default: target)")
    parser.add_argument("-o", "--output", dest="output_file", default="output.xlsx", help="Path to the output Excel file (.xlsx)")
    return parser.parse_args()

def auto_detect_time_col(df):
    # Check for datetime dtype
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Fallback: check column names
    time_keywords = ['time', 'date', '时间', '日期']
    for col in df.columns:
        if any(keyword in str(col).lower() for keyword in time_keywords):
            return col

    return None

def load_and_prepare_data(filepath):
    try:
        df = pd.read_excel(filepath)
    except Exception as e:
        print(f"Error reading {filepath}: {e}")
        sys.exit(1)

    time_col = auto_detect_time_col(df)
    if not time_col:
        print(f"Could not automatically detect a time column in {filepath}. Please ensure there is a datetime column or a column containing 'time', 'date', '时间', or '日期' in its name.")
        sys.exit(1)

    print(f"Detected time column '{time_col}' in {filepath}")

    # Ensure time column is datetime type
    try:
        df[time_col] = pd.to_datetime(df[time_col])
    except Exception as e:
        print(f"Error converting column '{time_col}' to datetime in {filepath}: {e}")
        sys.exit(1)

    # Sort by time column, necessary for merge_asof
    df = df.sort_values(by=time_col).reset_index(drop=True)
    return df, time_col

def align_data(lab_df, rt_df, lab_time_col, rt_time_col):
    print("Aligning data using nearest timestamps...")
    # Rename RT time column to match LAB time column for merge_asof if different
    if lab_time_col != rt_time_col:
        rt_df = rt_df.rename(columns={rt_time_col: lab_time_col})
        rt_time_col = lab_time_col

    merged_df = pd.merge_asof(lab_df, rt_df, on=lab_time_col, direction='nearest')
    return merged_df, lab_time_col

def split_and_scale_data(df, time_col, target_col, selected_features):
    # Sort by time to ensure sequential split
    df = df.sort_values(by=time_col).reset_index(drop=True)

    # 70% train, 15% val, 15% test
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    # Handle NaNs using median of training set
    from sklearn.impute import SimpleImputer
    imputer = SimpleImputer(strategy='median')
    X_train = imputer.fit_transform(X_train)
    X_val = imputer.transform(X_val)
    X_test = imputer.transform(X_test)

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train_scaled = scaler_X.fit_transform(X_train)
    X_val_scaled = scaler_X.transform(X_val)
    X_test_scaled = scaler_X.transform(X_test)

    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
    y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1)).flatten()
    y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).flatten()

    return (X_train_scaled, y_train_scaled), (X_val_scaled, y_val_scaled), (X_test_scaled, y_test_scaled), test_df, scaler_y

class SimpleLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=1):
        super(SimpleLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x expected shape: (batch, seq_len=1, features)
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def train_lstm(X_train, y_train, X_val, y_val, input_size, hidden_size, lr, epochs=50, batch_size=32):
    X_train_t = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    X_val_t = torch.tensor(X_val, dtype=torch.float32).unsqueeze(1)
    y_val_t = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)

    dataset = TensorDataset(X_train_t, y_train_t)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = SimpleLSTM(input_size=input_size, hidden_size=hidden_size)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float('inf')
    best_model_state = None

    for epoch in range(epochs):
        model.train()
        for batch_X, batch_y in dataloader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_t)
            val_loss = criterion(val_outputs, y_val_t).item()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = model.state_dict().copy()

    model.load_state_dict(best_model_state)
    return model, best_val_loss

def train_and_tune_models(train_data, val_data):
    X_train, y_train = train_data
    X_val, y_val = val_data

    print("Tuning SVR...")
    svr_param_grid = {'C': [0.1, 1, 10], 'gamma': ['scale', 'auto', 0.1, 0.01], 'kernel': ['rbf']}
    best_svr = None
    best_svr_score = float('inf')

    for params in ParameterGrid(svr_param_grid):
        model = SVR(**params)
        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        score = root_mean_squared_error(y_val, preds)
        if score < best_svr_score:
            best_svr_score = score
            best_svr = model

    print("Tuning PLS...")
    max_comp = min(X_train.shape[1], 10)
    if max_comp < 1: max_comp = 1
    pls_param_grid = {'n_components': range(1, max_comp + 1)}
    best_pls = None
    best_pls_score = float('inf')

    for params in ParameterGrid(pls_param_grid):
        model = PLSRegression(**params)
        model.fit(X_train, y_train)
        preds = model.predict(X_val).flatten()
        score = root_mean_squared_error(y_val, preds)
        if score < best_pls_score:
            best_pls_score = score
            best_pls = model

    print("Tuning LSTM...")
    lstm_param_grid = {'hidden_size': [32, 64], 'lr': [0.01, 0.001]}
    best_lstm = None
    best_lstm_score = float('inf')

    for params in ParameterGrid(lstm_param_grid):
        model, val_loss = train_lstm(X_train, y_train, X_val, y_val, input_size=X_train.shape[1],
                                     hidden_size=params['hidden_size'], lr=params['lr'])
        if val_loss < best_lstm_score:
            best_lstm_score = val_loss
            best_lstm = model

    return {'SVR': best_svr, 'PLS': best_pls, 'LSTM': best_lstm}

def select_features(df, target_col, time_col, threshold=0.1):
    print(f"Selecting features based on correlation with {target_col} (threshold: {threshold})...")
    # Exclude time column and non-numeric columns for correlation
    numeric_df = df.select_dtypes(include=['number'])

    if target_col not in numeric_df.columns:
        print(f"Target column {target_col} must be numeric.")
        sys.exit(1)

    correlations = numeric_df.corr()[target_col].abs()

    # Select features with correlation > threshold
    selected_features = correlations[correlations > threshold].index.tolist()
    selected_features.remove(target_col)

    print(f"Selected {len(selected_features)} features.")

    # Return dataframe with only time, target, and selected features
    return df[[time_col, target_col] + selected_features], selected_features

def evaluate_and_export(models, test_data, test_df, scaler_y, target_col, output_file):
    X_test, y_test_scaled = test_data
    y_test_true = test_df[target_col].values

    results_df = test_df.copy()
    metrics = []

    print("Evaluating models on test set...")

    # Evaluate SVR
    svr_preds_scaled = models['SVR'].predict(X_test)
    svr_preds = scaler_y.inverse_transform(svr_preds_scaled.reshape(-1, 1)).flatten()
    results_df['SVR_pred'] = svr_preds
    svr_rmse = root_mean_squared_error(y_test_true, svr_preds)
    metrics.append({'Model': 'SVR', 'RMSE': svr_rmse})
    print(f"SVR RMSE: {svr_rmse:.4f}")

    # Evaluate PLS
    pls_preds_scaled = models['PLS'].predict(X_test).flatten()
    pls_preds = scaler_y.inverse_transform(pls_preds_scaled.reshape(-1, 1)).flatten()
    results_df['PLS_pred'] = pls_preds
    pls_rmse = root_mean_squared_error(y_test_true, pls_preds)
    metrics.append({'Model': 'PLS', 'RMSE': pls_rmse})
    print(f"PLS RMSE: {pls_rmse:.4f}")

    # Evaluate LSTM
    models['LSTM'].eval()
    with torch.no_grad():
        X_test_t = torch.tensor(X_test, dtype=torch.float32).unsqueeze(1)
        lstm_preds_scaled = models['LSTM'](X_test_t).numpy().flatten()
        lstm_preds = scaler_y.inverse_transform(lstm_preds_scaled.reshape(-1, 1)).flatten()

    results_df['LSTM_pred'] = lstm_preds
    lstm_rmse = root_mean_squared_error(y_test_true, lstm_preds)
    metrics.append({'Model': 'LSTM', 'RMSE': lstm_rmse})
    print(f"LSTM RMSE: {lstm_rmse:.4f}")

    metrics_df = pd.DataFrame(metrics)

    print(f"Exporting results to {output_file}...")
    try:
        with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
            results_df.to_excel(writer, sheet_name='Predictions', index=False)
            metrics_df.to_excel(writer, sheet_name='Metrics', index=False)
        print("Export successful.")
    except Exception as e:
        print(f"Error exporting to Excel: {e}")

def main():
    args = parse_arguments()

    print("Loading laboratory data...")
    lab_df, lab_time_col = load_and_prepare_data(args.lab_data_file)

    if args.target_col not in lab_df.columns:
        print(f"Target column '{args.target_col}' not found in laboratory data.")
        sys.exit(1)

    print("Loading real-time data...")
    rt_df, rt_time_col = load_and_prepare_data(args.rt_data_file)

    merged_df, time_col = align_data(lab_df, rt_df, lab_time_col, rt_time_col)

    final_df, selected_features = select_features(merged_df, args.target_col, time_col)

    print(f"Final aligned shape: {final_df.shape}")

    train_data, val_data, test_data, test_df, scaler_y = split_and_scale_data(final_df, time_col, args.target_col, selected_features)

    models = train_and_tune_models(train_data, val_data)

    evaluate_and_export(models, test_data, test_df, scaler_y, args.target_col, args.output_file)

if __name__ == "__main__":
    main()
