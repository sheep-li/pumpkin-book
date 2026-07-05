import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
import os
import openpyxl

def detect_time_col(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Try parsing
    for col in df.columns:
        try:
            # Check a few elements to see if they can be parsed as datetime without failing immediately
            if pd.to_datetime(df[col].head(10), errors='coerce').notna().all():
                return col
        except Exception:
            continue

    # Check by common names
    for col in df.columns:
        if any(substr in str(col).lower() for substr in ['time', 'date', 'timestamp', '时间', '日期']):
            return col
    raise ValueError("Could not auto-detect time column.")

def align_data(lab_df, rt_df):
    # Detect time columns
    lab_time_col = detect_time_col(lab_df)
    rt_time_col = detect_time_col(rt_df)

    # Ensure they are datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col], errors='coerce')
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col], errors='coerce')

    # Drop rows where time is NaT
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort by time
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Identify rt columns to check post-merge to ensure we can drop un-matched real-time rows
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]

    # Merge asof
    merged_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='backward', suffixes=('', '_rt'))

    # Determine the actual names of the rt columns in the merged dataframe
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]

    # Drop rows that didn't find any real-time match
    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    # Fill remaining missing values with ffill then bfill
    merged_df = merged_df.ffill().bfill()

    return merged_df, lab_time_col

def select_features(df, target_col, time_col):
    # Drop non-numeric and time column for correlation
    numeric_df = df.select_dtypes(include=[np.number])
    if time_col in numeric_df.columns:
        numeric_df = numeric_df.drop(columns=[time_col])

    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column '{target_col}' not found in numeric columns.")

    correlations = numeric_df.corr()[target_col].drop(target_col)

    # Select features with some correlation, say abs(corr) > 0.01 to filter out completely random noise if needed,
    # but for robustness we'll just take top K or all if K is small.
    # Let's take all that have at least some correlation, or just drop NaNs.
    valid_features = correlations.dropna().index.tolist()

    # Just to have a basic selection, let's keep all valid numeric features except the target itself
    return valid_features

class SimpleLSTM(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(SimpleLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def create_sequences(data, target, seq_length):
    xs = []
    ys = []
    for i in range(len(data) - seq_length + 1):
        x = data[i:(i + seq_length)]
        y = target[i + seq_length - 1]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

def train_lstm(X_train, y_train, X_val, y_val, seq_length=3):
    if len(X_train) <= seq_length:
        return None, seq_length

    X_train_seq, y_train_seq = create_sequences(X_train, y_train, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val, y_val, seq_length)

    input_size = X_train.shape[1]

    best_loss = float('inf')
    best_model = None

    # Hyperparameter tuning for hidden_size
    for hidden_size in [16, 32]:
        model = SimpleLSTM(input_size, hidden_size)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

        train_tensor_X = torch.tensor(X_train_seq, dtype=torch.float32)
        train_tensor_y = torch.tensor(y_train_seq, dtype=torch.float32).view(-1, 1)
        val_tensor_X = torch.tensor(X_val_seq, dtype=torch.float32)
        val_tensor_y = torch.tensor(y_val_seq, dtype=torch.float32).view(-1, 1)

        epochs = 50
        for epoch in range(epochs):
            model.train()
            optimizer.zero_grad()
            outputs = model(train_tensor_X)
            loss = criterion(outputs.view(-1), train_tensor_y.view(-1))
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_outputs = model(val_tensor_X)
            val_loss = criterion(val_outputs.view(-1), val_tensor_y.view(-1)).item()

        if val_loss < best_loss:
            best_loss = val_loss
            best_model = model

    return best_model, seq_length

def main():
    parser = argparse.ArgumentParser(description='Soft Sensor Pipeline')
    parser.add_argument('lab_file', type=str, help='Path to laboratory data Excel file')
    parser.add_argument('rt_file', type=str, help='Path to real-time data Excel file')
    parser.add_argument('-o', '--output', type=str, required=True, help='Path for output Excel file')
    args = parser.parse_args()

    # Load data
    lab_df = pd.read_excel(args.lab_file)
    rt_df = pd.read_excel(args.rt_file)

    # 1. Align data
    merged_df, time_col = align_data(lab_df, rt_df)

    # Assume target is the first numeric column from lab_df that isn't the time_col
    # lab_df has 'target_variable', let's find it.
    lab_numeric_cols = lab_df.select_dtypes(include=[np.number]).columns.tolist()
    if time_col in lab_numeric_cols:
        lab_numeric_cols.remove(time_col)
    target_col = lab_numeric_cols[0]

    # 2. Feature selection
    features = select_features(merged_df, target_col, time_col)
    if not features:
        raise ValueError("No valid features found after correlation check.")

    # 3. Data Splitting (70% Train, 15% Val, 15% Test) sequentially
    n = len(merged_df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = merged_df.iloc[:train_end]
    val_df = merged_df.iloc[train_end:val_end]
    test_df = merged_df.iloc[val_end:]

    X_train = train_df[features].values
    y_train = train_df[target_col].values
    X_val = val_df[features].values
    y_val = val_df[target_col].values
    X_test = test_df[features].values
    y_test = test_df[target_col].values

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # For sklearn grid search with predefined split
    # Combine Train and Val
    X_train_val = np.vstack((X_train_scaled, X_val_scaled))
    y_train_val = np.concatenate((y_train, y_val))

    # Create test fold array: -1 for train, 0 for val
    test_fold = np.concatenate([-1 * np.ones(len(X_train_scaled)), np.zeros(len(X_val_scaled))])
    ps = PredefinedSplit(test_fold)

    # Ensure validation set isn't empty, fallback to basic CV if needed
    cv = ps if len(X_val_scaled) > 0 else 3

    # 4. Train SVR
    svr = SVR()
    svr_params = {'C': [0.1, 1, 10], 'gamma': ['scale', 'auto', 0.1]}
    svr_gs = GridSearchCV(svr, svr_params, cv=cv, scoring='neg_mean_squared_error')
    svr_gs.fit(X_train_val, y_train_val)
    best_svr = svr_gs.best_estimator_
    svr_preds = best_svr.predict(X_test_scaled)

    # 5. Train PLS
    max_comp = min(len(features), len(X_train_val))
    pls = PLSRegression()
    pls_params = {'n_components': range(1, max_comp + 1)}
    pls_gs = GridSearchCV(pls, pls_params, cv=cv, scoring='neg_mean_squared_error')
    pls_gs.fit(X_train_val, y_train_val)
    best_pls = pls_gs.best_estimator_
    pls_preds = best_pls.predict(X_test_scaled).flatten()

    # 6. Train LSTM
    seq_length = 3
    lstm_model, used_seq_length = train_lstm(X_train_scaled, y_train, X_val_scaled, y_val, seq_length)
    if lstm_model is not None:
        X_test_seq, _ = create_sequences(X_test_scaled, y_test, used_seq_length)
        if len(X_test_seq) > 0:
            lstm_model.eval()
            with torch.no_grad():
                test_tensor_X = torch.tensor(X_test_seq, dtype=torch.float32)
                lstm_preds_seq = lstm_model(test_tensor_X).view(-1).numpy()

            # Pad predictions with NaNs to align with original test set
            lstm_preds = np.full(len(y_test), np.nan)
            lstm_preds[used_seq_length - 1:] = lstm_preds_seq
        else:
            lstm_preds = np.full(len(y_test), np.nan)
    else:
        lstm_preds = np.full(len(y_test), np.nan)

    # 7. Calculate RMSE
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    # Mask NaNs for LSTM RMSE
    valid_lstm_idx = ~np.isnan(lstm_preds)
    if valid_lstm_idx.sum() > 0:
        lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        lstm_rmse = np.nan

    print(f"SVR RMSE: {svr_rmse}")
    print(f"PLS RMSE: {pls_rmse}")
    print(f"LSTM RMSE: {lstm_rmse}")

    # 8. Output Results to Excel
    out_df = pd.DataFrame({
        'Timestamp': test_df[time_col].values,
        'True_Target': y_test,
        'SVR_Pred': svr_preds,
        'PLS_Pred': pls_preds,
        'LSTM_Pred': lstm_preds
    })

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output, engine='openpyxl') as writer:
        out_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Results saved to {args.output}")

if __name__ == '__main__':
    main()
