import argparse
import numpy as np
import pandas as pd
import openpyxl
import copy
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

def find_time_column(df):
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # Try parsing the first few rows
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].dropna().head(10))
            return col
        except:
            continue
    return None

def preprocess_and_align(lab_file, rt_file):
    # Read files
    df_lab = pd.read_excel(lab_file)
    df_rt = pd.read_excel(rt_file)

    # Find time columns
    time_col_lab = find_time_column(df_lab)
    time_col_rt = find_time_column(df_rt)

    if not time_col_lab or not time_col_rt:
        raise ValueError("Could not find time columns in one or both files.")

    # Convert to datetime and sort
    df_lab[time_col_lab] = pd.to_datetime(df_lab[time_col_lab])
    df_rt[time_col_rt] = pd.to_datetime(df_rt[time_col_rt])

    df_lab = df_lab.dropna(subset=[time_col_lab]).sort_values(time_col_lab)
    df_rt = df_rt.dropna(subset=[time_col_rt]).sort_values(time_col_rt)

    # Align data using merge_asof
    df_merged = pd.merge_asof(
        df_lab,
        df_rt,
        left_on=time_col_lab,
        right_on=time_col_rt,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Drop rows where real-time data wasn't matched
    rt_cols = [c for c in df_merged.columns if c not in df_lab.columns and c != time_col_rt]
    if len(rt_cols) > 0:
        df_merged = df_merged.dropna(subset=rt_cols, how='all')

    # Ensure forward and backward fill for numeric columns to handle internal NaNs
    num_cols = df_merged.select_dtypes(include=[np.number]).columns
    df_merged[num_cols] = df_merged[num_cols].ffill().bfill()

    return df_merged, time_col_lab, time_col_rt

def split_data(df):
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    return train_df, val_df, test_df

def select_features(train_df, df_merged, target_col):
    num_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
    if target_col in num_cols:
        num_cols.remove(target_col)

    selected_features = []
    for col in num_cols:
        corr = train_df[col].corr(train_df[target_col])
        if pd.notna(corr) and abs(corr) > 0.1:
            selected_features.append(col)

    if not selected_features:
        # Fallback if no features selected
        selected_features = num_cols

    return selected_features

def create_predefined_split(X_train, X_val):
    test_fold = np.concatenate([
        np.full(len(X_train), -1),
        np.full(len(X_val), 0)
    ])
    return PredefinedSplit(test_fold)

# --- PyTorch LSTM Model ---
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.linear = nn.Linear(hidden_size, 1)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        out = self.linear(lstm_out[:, -1, :])
        return out

def create_sequences(X, y, seq_length):
    xs, ys = [], []
    for i in range(len(X) - seq_length + 1):
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length - 1])
    return np.array(xs), np.array(ys)

def train_lstm(X_train, y_train, X_val, y_val, X_test, y_test, seq_length=3):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train.values, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val.values, seq_length)
    X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test.values, seq_length)

    # Grid search params
    hidden_sizes = [16, 32]
    learning_rates = [0.01, 0.001]
    best_loss = float('inf')
    best_model_state = None
    best_params = {}

    for hidden_size in hidden_sizes:
        for lr in learning_rates:
            model = LSTMModel(input_size=X_train_seq.shape[2], hidden_size=hidden_size)
            criterion = nn.MSELoss()
            optimizer = optim.Adam(model.parameters(), lr=lr)

            train_dataset = TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32),
                                          torch.tensor(y_train_seq, dtype=torch.float32))
            train_loader = DataLoader(train_dataset, batch_size=16, shuffle=False)

            val_X_t = torch.tensor(X_val_seq, dtype=torch.float32)
            val_y_t = torch.tensor(y_val_seq, dtype=torch.float32)

            patience = 10
            patience_counter = 0
            min_val_loss = float('inf')

            for epoch in range(100):
                model.train()
                for batch_x, batch_y in train_loader:
                    optimizer.zero_grad()
                    out = model(batch_x)
                    loss = criterion(out.view(-1), batch_y.view(-1))
                    loss.backward()
                    optimizer.step()

                model.eval()
                with torch.no_grad():
                    val_out = model(val_X_t)
                    val_loss = criterion(val_out.view(-1), val_y_t.view(-1)).item()

                if val_loss < min_val_loss:
                    min_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1

                if patience_counter >= patience:
                    break

            if min_val_loss < best_loss:
                best_loss = min_val_loss
                best_model_state = copy.deepcopy(model.state_dict())
                best_params = {'hidden_size': hidden_size, 'lr': lr}

    # Evaluate best model
    best_model = LSTMModel(input_size=X_train_seq.shape[2], hidden_size=best_params['hidden_size'])
    best_model.load_state_dict(best_model_state)
    best_model.eval()

    with torch.no_grad():
        test_X_t = torch.tensor(X_test_seq, dtype=torch.float32)
        test_preds = best_model(test_X_t).view(-1).numpy()

    # Pad predictions with NaNs for the initial sequence items
    padded_test_preds = np.full(len(y_test), np.nan)
    padded_test_preds[seq_length - 1:] = test_preds

    return padded_test_preds

def main():
    parser = argparse.ArgumentParser(description="Soft Sensor Data Pipeline")
    parser.add_argument("lab_data", help="Path to laboratory data file (.xlsx)")
    parser.add_argument("rt_data", help="Path to real-time data file (.xlsx)")
    parser.add_argument("-o", "--output", default="output.xlsx", help="Output file path (.xlsx)")
    args = parser.parse_args()

    print("Aligning data...")
    df_merged, time_col_lab, time_col_rt = preprocess_and_align(args.lab_data, args.rt_data)

    # Assume the first numerical column from lab data is the target
    lab_num_cols = pd.read_excel(args.lab_data).select_dtypes(include=[np.number]).columns
    if len(lab_num_cols) == 0:
        raise ValueError("No numeric columns found in lab data to act as target variable.")
    target_col = lab_num_cols[0]

    print(f"Target variable identified as: {target_col}")

    # Ensure target exists and drop NaNs in target
    df_merged = df_merged.dropna(subset=[target_col])

    print("Splitting data...")
    train_df, val_df, test_df = split_data(df_merged)

    print("Selecting features...")
    features = select_features(train_df, df_merged, target_col)
    print(f"Selected {len(features)} features.")

    X_train, y_train = train_df[features], train_df[target_col]
    X_val, y_val = val_df[features], val_df[target_col]
    X_test, y_test = test_df[features], test_df[target_col]

    # For sklearn hyperparameter tuning using predefined split
    X_train_val = pd.concat([X_train, X_val])
    y_train_val = pd.concat([y_train, y_val])
    ps = create_predefined_split(X_train, X_val)

    # --- SVR ---
    print("Training SVR...")
    svr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_params = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto', 0.1, 0.01]
    }

    try:
        svr_grid = GridSearchCV(svr_pipeline, svr_params, cv=ps, scoring='neg_mean_squared_error')
        svr_grid.fit(X_train_val, y_train_val)
        best_svr = svr_grid.best_estimator_
    except ValueError:
        # Fallback to standard CV if predefined split fails
        svr_grid = GridSearchCV(svr_pipeline, svr_params, cv=3, scoring='neg_mean_squared_error')
        svr_grid.fit(X_train_val, y_train_val)
        best_svr = svr_grid.best_estimator_

    svr_preds = best_svr.predict(X_test)
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5

    # --- PLS ---
    print("Training PLS...")
    pls_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])

    max_components = min(len(features), len(X_train_val))
    pls_params = {
        'pls__n_components': range(1, min(10, max_components + 1))
    }

    try:
        pls_grid = GridSearchCV(pls_pipeline, pls_params, cv=ps, scoring='neg_mean_squared_error')
        pls_grid.fit(X_train_val, y_train_val)
        best_pls = pls_grid.best_estimator_
    except ValueError:
        pls_grid = GridSearchCV(pls_pipeline, pls_params, cv=3, scoring='neg_mean_squared_error')
        pls_grid.fit(X_train_val, y_train_val)
        best_pls = pls_grid.best_estimator_

    pls_preds = best_pls.predict(X_test).flatten()
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    # --- LSTM ---
    print("Training LSTM...")
    lstm_preds = train_lstm(X_train, y_train, X_val, y_val, X_test, y_test, seq_length=3)

    # Calculate RMSE ignoring NaNs
    valid_lstm_idx = ~np.isnan(lstm_preds)
    if valid_lstm_idx.sum() > 0:
        lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        lstm_rmse = np.nan

    print(f"Test RMSE - SVR: {svr_rmse:.4f}, PLS: {pls_rmse:.4f}, LSTM: {lstm_rmse:.4f}")

    # Prepare output files
    print(f"Saving results to {args.output}...")

    # Predictions Sheet
    results_df = pd.DataFrame({
        'Time': test_df[time_col_lab],
        'True_Value': y_test,
        'SVR_Pred': svr_preds,
        'PLS_Pred': pls_preds,
        'LSTM_Pred': lstm_preds
    })

    # Metrics Sheet
    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output, engine='openpyxl') as writer:
        results_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print("Done!")

if __name__ == "__main__":
    main()
