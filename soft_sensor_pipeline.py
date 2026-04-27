import argparse
import pandas as pd
import numpy as np
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import root_mean_squared_error

def detect_time_column(df):
    """Detect the time column in a dataframe."""
    # Check for common names
    common_names = ['time', 'date', 'timestamp']
    for col in df.columns:
        if str(col).lower() in common_names or any(name in str(col).lower() for name in common_names):
            return col

    # Try parsing first 10 rows
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except:
            continue

    raise ValueError("Could not automatically detect time column.")

def align_data(lab_df, rt_df):
    """Align laboratory data (base) with real-time data."""
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    # Drop NaNs in time columns
    lab_df = lab_df.dropna(subset=[lab_time_col]).copy()
    rt_df = rt_df.dropna(subset=[rt_time_col]).copy()

    # Ensure they are datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort by time column
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Merge using merge_asof
    merged_df = pd.merge_asof(
        lab_df, rt_df,
        left_on=lab_time_col, right_on=rt_time_col,
        direction='backward'
    )

    # Post-merge cleaning
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]

    # Drop completely empty real-time rows post-merge
    merged_df = merged_df.dropna(subset=rt_cols_to_check, how='all').reset_index(drop=True)

    # Impute missing values with forward fill then backward fill
    merged_df[rt_cols_to_check] = merged_df[rt_cols_to_check].ffill().bfill()

    return merged_df, lab_time_col, rt_cols_to_check

def split_data(df, time_col):
    """Sequentially split data into 70% train, 15% valid, 15% test."""
    n = len(df)
    train_end = int(n * 0.7)
    valid_end = int(n * 0.85)

    train_df = df.iloc[:train_end].copy()
    valid_df = df.iloc[train_end:valid_end].copy()
    test_df = df.iloc[valid_end:].copy()

    return train_df, valid_df, test_df

def select_features(train_df, target_col, feature_cols):
    """Feature selection using Pearson correlation on training set."""
    # Ensure numeric columns
    numeric_df = train_df[feature_cols + [target_col]].select_dtypes(include=[np.number])
    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column '{target_col}' is not numeric.")

    correlations = numeric_df.corr()[target_col].drop(target_col)

    # Select features with absolute correlation > 0.1
    selected_features = correlations[correlations.abs() > 0.1].index.tolist()
    return selected_features

def tune_svr(train_X, train_y, valid_X, valid_y):
    """Tune SVR hyperparameters on validation set."""
    best_rmse = float('inf')
    best_model = None

    C_params = [0.1, 1.0, 10.0]
    gamma_params = ['scale', 'auto', 0.1, 0.01]

    for C in C_params:
        for gamma in gamma_params:
            model = Pipeline([
                ('scaler', StandardScaler()),
                ('svr', SVR(C=C, gamma=gamma))
            ])
            model.fit(train_X, train_y)
            preds = model.predict(valid_X)
            rmse = root_mean_squared_error(valid_y, preds)

            if rmse < best_rmse:
                best_rmse = rmse
                best_model = model

    return best_model

def tune_pls(train_X, train_y, valid_X, valid_y):
    """Tune PLS hyperparameters on validation set."""
    best_rmse = float('inf')
    best_model = None

    max_components = min(len(train_X.columns), len(train_X) - 1)
    if max_components < 1:
        max_components = 1

    n_components_params = range(1, max_components + 1)

    for n in n_components_params:
        model = Pipeline([
            ('scaler', StandardScaler()),
            ('pls', PLSRegression(n_components=n))
        ])
        model.fit(train_X, train_y)
        preds = model.predict(valid_X).flatten()
        rmse = root_mean_squared_error(valid_y, preds)

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model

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

def create_sequences(X, y, seq_length):
    xs, ys = [], []
    for i in range(len(X) - seq_length):
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length])
    return np.array(xs), np.array(ys)

def tune_lstm(train_X, train_y, valid_X, valid_y):
    """Tune PyTorch LSTM hyperparameters on validation set using sliding windows."""
    # Scale data first for LSTM
    scaler = StandardScaler()
    train_X_scaled = scaler.fit_transform(train_X)
    valid_X_scaled = scaler.transform(valid_X)

    # We must convert y to numpy if it's pandas Series
    train_y_np = train_y.values if isinstance(train_y, pd.Series) else train_y
    valid_y_np = valid_y.values if isinstance(valid_y, pd.Series) else valid_y

    hidden_sizes = [16, 32]
    lrs = [0.01, 0.001]
    seq_lengths = [3, 5]

    best_rmse = float('inf')
    best_model_state = None
    best_params = None
    best_scaler = scaler

    for seq_len in seq_lengths:
        # Check if sequence length is larger than dataset
        if len(train_X) <= seq_len or len(valid_X) <= seq_len:
            continue

        X_train_seq, y_train_seq = create_sequences(train_X_scaled, train_y_np, seq_len)
        X_valid_seq, y_valid_seq = create_sequences(valid_X_scaled, valid_y_np, seq_len)

        train_dataset = TensorDataset(torch.Tensor(X_train_seq), torch.Tensor(y_train_seq))
        train_loader = DataLoader(train_dataset, batch_size=8, shuffle=False)

        for hidden_size in hidden_sizes:
            for lr in lrs:
                model = LSTMModel(input_size=train_X.shape[1], hidden_size=hidden_size)
                criterion = nn.MSELoss()
                optimizer = optim.Adam(model.parameters(), lr=lr)

                # Train for a few epochs
                epochs = 20
                for epoch in range(epochs):
                    model.train()
                    for batch_X, batch_y in train_loader:
                        optimizer.zero_grad()
                        outputs = model(batch_X)
                        loss = criterion(outputs.view(-1), batch_y.view(-1))
                        loss.backward()
                        optimizer.step()

                # Evaluate on validation
                model.eval()
                with torch.no_grad():
                    valid_outputs = model(torch.Tensor(X_valid_seq))
                    rmse = root_mean_squared_error(y_valid_seq, valid_outputs.numpy().flatten())

                if rmse < best_rmse:
                    best_rmse = rmse
                    best_model_state = copy.deepcopy(model.state_dict())
                    best_params = {'hidden_size': hidden_size, 'seq_length': seq_len}

    return best_model_state, best_params, best_scaler

def predict_lstm(model_state, params, scaler, X, y):
    """Generate predictions using the trained LSTM."""
    if model_state is None or params is None:
        return np.full(len(X), np.nan)

    seq_len = params['seq_length']
    hidden_size = params['hidden_size']

    if len(X) <= seq_len:
        return np.full(len(X), np.nan)

    X_scaled = scaler.transform(X)
    y_np = y.values if isinstance(y, pd.Series) else y

    X_seq, _ = create_sequences(X_scaled, y_np, seq_len)

    model = LSTMModel(input_size=X.shape[1], hidden_size=hidden_size)
    model.load_state_dict(model_state)
    model.eval()

    with torch.no_grad():
        preds = model(torch.Tensor(X_seq)).numpy().flatten()

    # Pad the beginning with NaNs because sequence creates offset
    padded_preds = np.full(len(X), np.nan)
    padded_preds[seq_len:] = preds
    return padded_preds


def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Pipeline")
    parser.add_argument("lab_data_file", help="Path to the laboratory data file (.xlsx)")
    parser.add_argument("rt_data_file", help="Path to the real-time data file (.xlsx)")
    parser.add_argument("-o", "--output_file", required=True, help="Path to the output results file (.xlsx)")

    args = parser.parse_args()

    print(f"Loading data from {args.lab_data_file} and {args.rt_data_file}...")
    lab_df = pd.read_excel(args.lab_data_file)
    rt_df = pd.read_excel(args.rt_data_file)

    print("Aligning data...")
    merged_df, time_col, rt_cols = align_data(lab_df, rt_df)

    print("Alignment complete. Shape:", merged_df.shape)

    # Assume the first non-time column in lab_df is the primary target
    lab_cols = [c for c in lab_df.columns if c != detect_time_column(lab_df)]
    target_col = lab_cols[0]
    print(f"Using '{target_col}' as target variable.")

    print("Splitting data...")
    train_df, valid_df, test_df = split_data(merged_df, time_col)

    print("Selecting features...")
    selected_features = select_features(train_df, target_col, rt_cols)
    print(f"Selected {len(selected_features)} features: {selected_features}")

    if len(selected_features) == 0:
        print("Warning: No features selected. Falling back to all real-time features.")
        selected_features = rt_cols

    train_X, train_y = train_df[selected_features], train_df[target_col]
    valid_X, valid_y = valid_df[selected_features], valid_df[target_col]
    test_X, test_y = test_df[selected_features], test_df[target_col]

    print("Training and tuning SVR...")
    svr_model = tune_svr(train_X, train_y, valid_X, valid_y)

    print("Training and tuning PLS...")
    pls_model = tune_pls(train_X, train_y, valid_X, valid_y)

    print("Training and tuning LSTM...")
    lstm_state, lstm_params, lstm_scaler = tune_lstm(train_X, train_y, valid_X, valid_y)

    print("Evaluating models on Test Set...")
    svr_test_preds = svr_model.predict(test_X)
    svr_rmse = root_mean_squared_error(test_y, svr_test_preds)

    pls_test_preds = pls_model.predict(test_X).flatten()
    pls_rmse = root_mean_squared_error(test_y, pls_test_preds)

    lstm_test_preds = predict_lstm(lstm_state, lstm_params, lstm_scaler, test_X, test_y)
    # properly ignore initial NaNs in LSTM sliding window predictions
    valid_lstm_idx = ~np.isnan(lstm_test_preds)
    if valid_lstm_idx.sum() > 0:
        lstm_rmse = root_mean_squared_error(test_y.values[valid_lstm_idx], lstm_test_preds[valid_lstm_idx])
    else:
        lstm_rmse = float('nan')

    print("\n--- Test Results (RMSE) ---")
    print(f"SVR RMSE: {svr_rmse:.4f}")
    print(f"PLS RMSE: {pls_rmse:.4f}")
    print(f"LSTM RMSE: {lstm_rmse:.4f}")

    print("Saving test set results to Excel...")
    results_df = pd.DataFrame({
        'True_Value': test_y.values,
        'SVR_Prediction': svr_test_preds,
        'PLS_Prediction': pls_test_preds,
        'LSTM_Prediction': lstm_test_preds
    })

    # Prepend time column for reference
    results_df.insert(0, time_col, test_df[time_col].values)

    results_df.to_excel(args.output_file, index=False)
    print(f"Test results saved to {args.output_file}")

if __name__ == "__main__":
    main()
