import argparse
import pandas as pd
import numpy as np
import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import root_mean_squared_error

def train_svr_model(X_train, y_train, X_valid, y_valid):
    print("Training SVR model...")
    best_rmse = float('inf')
    best_model = None

    # Simple grid search for SVR
    for C in [0.1, 1, 10]:
        for epsilon in [0.01, 0.1, 0.2]:
            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('svr', SVR(C=C, epsilon=epsilon))
            ])
            pipeline.fit(X_train, y_train)
            preds = pipeline.predict(X_valid)
            rmse = root_mean_squared_error(y_valid, preds)
            if rmse < best_rmse:
                best_rmse = rmse
                best_model = pipeline

    print(f"Best SVR Validation RMSE: {best_rmse}")
    return best_model

def train_pls_model(X_train, y_train, X_valid, y_valid):
    print("Training PLS model...")
    best_rmse = float('inf')
    best_model = None

    max_components = min(10, X_train.shape[1])
    # Grid search for PLS components
    for n_components in range(1, max_components + 1):
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('pls', PLSRegression(n_components=n_components))
        ])
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_valid).flatten()
        rmse = root_mean_squared_error(y_valid, preds)
        if rmse < best_rmse:
            best_rmse = rmse
            best_model = pipeline

    print(f"Best PLS Validation RMSE: {best_rmse}")
    return best_model

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def create_sequences(data, target, seq_length):
    xs = []
    ys = []
    for i in range(len(data) - seq_length):
        x = data[i:(i + seq_length)]
        y = target[i + seq_length]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

def train_lstm_model(X_train, y_train, X_valid, y_valid, seq_length=3):
    print("Training PyTorch LSTM model...")
    # Scale data for LSTM
    scaler_x = StandardScaler()
    scaler_y = StandardScaler()

    X_train_scaled = scaler_x.fit_transform(X_train)
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
    X_valid_scaled = scaler_x.transform(X_valid)
    y_valid_scaled = scaler_y.transform(y_valid.reshape(-1, 1)).flatten()

    X_tr_seq, y_tr_seq = create_sequences(X_train_scaled, y_train_scaled, seq_length)
    X_va_seq, y_va_seq = create_sequences(X_valid_scaled, y_valid_scaled, seq_length)

    if len(X_tr_seq) == 0 or len(X_va_seq) == 0:
        print("Warning: Not enough data for LSTM sequences.")
        return None, None, None

    train_data = TensorDataset(torch.from_numpy(X_tr_seq).float(), torch.from_numpy(y_tr_seq).float())
    valid_data = TensorDataset(torch.from_numpy(X_va_seq).float(), torch.from_numpy(y_va_seq).float())

    train_loader = DataLoader(train_data, batch_size=32, shuffle=False)
    valid_loader = DataLoader(valid_data, batch_size=32, shuffle=False)

    input_size = X_train.shape[1]

    best_val_loss = float('inf')
    best_model_state = None
    best_hidden_size = 0
    best_lr = 0

    # Grid search for LSTM
    for hidden_size in [16, 32]:
        for lr in [0.01, 0.001]:
            model = LSTMModel(input_size, hidden_size)
            criterion = nn.MSELoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)

            epochs = 30
            for epoch in range(epochs):
                model.train()
                for batch_x, batch_y in train_loader:
                    optimizer.zero_grad()
                    outputs = model(batch_x)
                    loss = criterion(outputs.view(-1), batch_y.view(-1))
                    loss.backward()
                    optimizer.step()

            # Validation
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch_x, batch_y in valid_loader:
                    outputs = model(batch_x)
                    loss = criterion(outputs.view(-1), batch_y.view(-1))
                    val_loss += loss.item()

            val_loss /= len(valid_loader)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = copy.deepcopy(model.state_dict())
                best_hidden_size = hidden_size
                best_lr = lr

    print(f"Best LSTM Validation Loss (Scaled): {best_val_loss} (hidden_size={best_hidden_size}, lr={best_lr})")

    best_model = LSTMModel(input_size, best_hidden_size)
    best_model.load_state_dict(best_model_state)

    return best_model, scaler_x, scaler_y


def detect_time_column(df):
    """Detects the time column in a dataframe."""
    common_names = ['time', 'date', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # Try parsing first 10 rows
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            try:
                pd.to_datetime(df[col].head(10))
                return col
            except Exception:
                pass
    return None

def load_and_align_data(lab_file, rt_file):
    print("Loading data...")
    lab_df = pd.read_excel(lab_file)
    rt_df = pd.read_excel(rt_file)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    if not lab_time_col or not rt_time_col:
        raise ValueError("Could not detect time column in one or both files.")

    print(f"Detected time columns: Lab='{lab_time_col}', RT='{rt_time_col}'")

    # Convert to datetime to be sure
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Drop NaNs in time columns
    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(by=lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(by=rt_time_col)

    print("Aligning data...")
    # pandas.merge_asof requires left and right dfs to be sorted by time
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    # Selective dropna: remove rows where ALL real-time data columns are NaN
    rt_cols_to_check = [col for col in rt_df.columns if col != rt_time_col]
    merged_df = merged_df.dropna(subset=rt_cols_to_check, how='all').reset_index(drop=True)

    print(f"Data aligned. Shape: {merged_df.shape}")
    return merged_df, lab_time_col

def split_data(df):
    """Splits data sequentially into 70% train, 15% validation, 15% test."""
    n = len(df)
    train_end = int(n * 0.7)
    valid_end = int(n * 0.85)

    train_df = df.iloc[:train_end].copy()
    valid_df = df.iloc[train_end:valid_end].copy()
    test_df = df.iloc[valid_end:].copy()

    return train_df, valid_df, test_df

def select_features(train_df, target_col, time_cols):
    """Selects numeric features based on absolute Pearson correlation > 0.1 with the target."""
    # Filter to strictly numeric columns only, excluding target and time columns
    numeric_df = train_df.select_dtypes(include=[np.number])
    potential_features = [col for col in numeric_df.columns if col != target_col and col not in time_cols]

    selected_features = []
    for col in potential_features:
        # Drop NaNs for correlation calculation
        valid_data = train_df[[col, target_col]].dropna()
        if len(valid_data) > 1:
            corr = valid_data[col].corr(valid_data[target_col])
            if abs(corr) > 0.1:
                selected_features.append(col)

    return selected_features


def main():
    parser = argparse.ArgumentParser(description="Soft Sensor Machine Learning Pipeline")
    parser.add_argument("lab_data_file", help="Path to the laboratory data .xlsx file")
    parser.add_argument("rt_data_file", help="Path to the real-time data .xlsx file")
    parser.add_argument("-o", "--output", default="output.xlsx", dest="output_file", help="Path to the output .xlsx file")
    args = parser.parse_args()

    merged_df, lab_time_col = load_and_align_data(args.lab_data_file, args.rt_data_file)

    # Assume the target is the first non-time column from the lab data
    # (or you could pass it as an argument, but the prompt says 'extract timestamp and data')
    lab_df = pd.read_excel(args.lab_data_file)
    lab_cols = list(lab_df.columns)
    lab_time = detect_time_column(lab_df)
    target_col = [c for c in lab_cols if c != lab_time][0]

    print(f"Detected target column: '{target_col}'")

    # Forward/Backward fill missing values in the entire dataset before splitting
    merged_df = merged_df.ffill().bfill()

    print("Splitting data sequentially (70/15/15)...")
    train_df, valid_df, test_df = split_data(merged_df)

    # Identify all possible time columns to exclude them from feature selection
    rt_df = pd.read_excel(args.rt_data_file)
    rt_time = detect_time_column(rt_df)
    time_cols = [lab_time, rt_time]

    print("Performing feature selection on training set...")
    selected_features = select_features(train_df, target_col, time_cols)
    print(f"Selected {len(selected_features)} features based on Pearson correlation > 0.1.")

    if len(selected_features) == 0:
        raise ValueError("No features selected! Correlation too low or data issue.")

    # Extract X and y arrays
    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_valid = valid_df[selected_features].values
    y_valid = valid_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    # Train and evaluate SVR
    svr_model = train_svr_model(X_train, y_train, X_valid, y_valid)
    svr_test_preds = svr_model.predict(X_test)
    svr_test_rmse = root_mean_squared_error(y_test, svr_test_preds)
    print(f"SVR Test RMSE: {svr_test_rmse}")

    # Train and evaluate PLS
    pls_model = train_pls_model(X_train, y_train, X_valid, y_valid)
    pls_test_preds = pls_model.predict(X_test).flatten()
    pls_test_rmse = root_mean_squared_error(y_test, pls_test_preds)
    print(f"PLS Test RMSE: {pls_test_rmse}")

    # Train and evaluate LSTM
    seq_length = 3
    lstm_model, scaler_x, scaler_y = train_lstm_model(X_train, y_train, X_valid, y_valid, seq_length=seq_length)

    lstm_test_preds = np.full(len(y_test), np.nan)
    if lstm_model is not None:
        X_test_scaled = scaler_x.transform(X_test)
        X_te_seq, y_te_seq = create_sequences(X_test_scaled, y_test, seq_length) # note: y_test not used for prediction here
        if len(X_te_seq) > 0:
            lstm_model.eval()
            with torch.no_grad():
                te_preds_scaled = lstm_model(torch.from_numpy(X_te_seq).float()).numpy()
                te_preds = scaler_y.inverse_transform(te_preds_scaled.reshape(-1, 1)).flatten()
                lstm_test_preds[seq_length:] = te_preds

            valid_lstm_idx = ~np.isnan(lstm_test_preds)
            if np.any(valid_lstm_idx):
                lstm_test_rmse = root_mean_squared_error(y_test[valid_lstm_idx], lstm_test_preds[valid_lstm_idx])
                print(f"LSTM Test RMSE: {lstm_test_rmse}")
            else:
                print("LSTM Test RMSE: N/A (not enough data)")
        else:
            print("LSTM Test RMSE: N/A (not enough data for sequences)")


    # Save initial predictions to test dataframe
    test_df['SVR_Pred'] = svr_test_preds
    test_df['PLS_Pred'] = pls_test_preds
    test_df['LSTM_Pred'] = lstm_test_preds

    # Output Generation
    print(f"Saving test set predictions and metrics to {args.output_file}...")

    # Create a metrics dataframe
    metrics_data = {
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_test_rmse, pls_test_rmse, lstm_test_rmse if 'lstm_test_rmse' in locals() else np.nan]
    }
    metrics_df = pd.DataFrame(metrics_data)

    with pd.ExcelWriter(args.output_file, engine='openpyxl') as writer:
        test_df.to_excel(writer, sheet_name='Test_Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Pipeline completed successfully. Output saved to {args.output_file}")

if __name__ == "__main__":
    main()
