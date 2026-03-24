import argparse
import pandas as pd
import numpy as np
import copy
import sys
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

def detect_time_column(df):
    time_cols = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']

    # Check for datetime dtypes first
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check for name matches
    for col in df.columns:
        if str(col).lower() in time_cols:
            return col

    # Try to convert columns to datetime to see if any works
    for col in df.columns:
        try:
            pd.to_datetime(df[col])
            return col
        except Exception:
            pass

    raise ValueError("Could not detect time column in dataframe.")

def align_data(lab_df, rt_df):
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    aligned_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='nearest')
    aligned_df = aligned_df.ffill().bfill()

    return aligned_df

def run_ml_pipeline(aligned_df, target_col):
    if target_col not in aligned_df.columns:
        raise ValueError(f"Target column '{target_col}' not found in the aligned data.")

    # Feature Selection
    numeric_df = aligned_df.select_dtypes(include=[np.number])
    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column '{target_col}' is not numeric.")

    correlations = numeric_df.corr()[target_col].abs()
    selected_features = correlations[correlations > 0.1].index.tolist()
    if target_col in selected_features:
        selected_features.remove(target_col)

    print(f"Selected {len(selected_features)} features with correlation > 0.1")

    X = numeric_df[selected_features].values
    y = numeric_df[target_col].values

    # 70/15/15 split sequentially
    n = len(X)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    results = {}
    metrics = {}

    results['True Values'] = y_test

    # SVR
    svr = Pipeline([('scaler', StandardScaler()), ('svr', SVR())])
    svr.fit(X_train, y_train)
    svr_preds = svr.predict(X_test)
    results['SVR_Predictions'] = svr_preds
    metrics['SVR_RMSE'] = root_mean_squared_error(y_test, svr_preds)

    # PLS
    pls = Pipeline([('scaler', StandardScaler()), ('pls', PLSRegression(n_components=min(2, len(selected_features))))])
    pls.fit(X_train, y_train)
    pls_preds = pls.predict(X_test).ravel()
    results['PLS_Predictions'] = pls_preds
    metrics['PLS_RMSE'] = root_mean_squared_error(y_test, pls_preds)

    # LSTM
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train_scaled = scaler_X.fit_transform(X_train)
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
    X_val_scaled = scaler_X.transform(X_val)
    y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1)).ravel()
    X_test_scaled = scaler_X.transform(X_test)

    X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32).unsqueeze(1)
    y_train_t = torch.tensor(y_train_scaled, dtype=torch.float32).unsqueeze(1)
    X_val_t = torch.tensor(X_val_scaled, dtype=torch.float32).unsqueeze(1)
    y_val_t = torch.tensor(y_val_scaled, dtype=torch.float32).unsqueeze(1)
    X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32).unsqueeze(1)

    class SimpleLSTM(nn.Module):
        def __init__(self, input_size, hidden_size=32, num_layers=1):
            super().__init__()
            self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
            self.linear = nn.Linear(hidden_size, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            out = self.linear(out[:, -1, :])
            return out

    model = SimpleLSTM(input_size=len(selected_features))
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    best_val_loss = float('inf')
    best_model_state = None

    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)

    for epoch in range(100):
        model.train()
        for batch_X, batch_y in train_loader:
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
            best_model_state = copy.deepcopy(model.state_dict())

    if best_model_state:
        model.load_state_dict(best_model_state)

    model.eval()
    with torch.no_grad():
        lstm_preds_scaled = model(X_test_t).numpy()
        lstm_preds = scaler_y.inverse_transform(lstm_preds_scaled).ravel()

    results['LSTM_Predictions'] = lstm_preds
    metrics['LSTM_RMSE'] = root_mean_squared_error(y_test, lstm_preds)

    return pd.DataFrame(results), pd.DataFrame([metrics])


def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Data Alignment and ML Pipeline")
    parser.add_argument("lab_data", help="Path to laboratory data file (.xlsx)")
    parser.add_argument("rt_data", help="Path to real-time data file (.xlsx)")
    parser.add_argument("target_col", nargs='?', help="Target column for the ML pipeline (optional)", default=None)
    parser.add_argument("-o", "--output", required=True, help="Path to output file (.xlsx)")

    args = parser.parse_args()

    print(f"Reading lab data from {args.lab_data}...")
    lab_df = pd.read_excel(args.lab_data)

    print(f"Reading real-time data from {args.rt_data}...")
    rt_df = pd.read_excel(args.rt_data)

    print("Aligning data...")
    aligned_df = align_data(lab_df, rt_df)

    if args.target_col:
        print(f"Target column '{args.target_col}' provided. Running ML pipeline...")
        results_df, metrics_df = run_ml_pipeline(aligned_df, args.target_col)

        print("Writing results to Excel...")
        with pd.ExcelWriter(args.output, engine='openpyxl') as writer:
            aligned_df.to_excel(writer, sheet_name='Aligned_Data', index=False)
            results_df.to_excel(writer, sheet_name='Predictions', index=False)
            metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

        print("Metrics:")
        print(metrics_df)
    else:
        print("No target column provided. Outputting aligned data only...")
        aligned_df.to_excel(args.output, index=False)

    print(f"Done. Output saved to {args.output}")

if __name__ == "__main__":
    main()
