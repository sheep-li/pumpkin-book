import argparse
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import ParameterGrid
import torch
import torch.nn as nn
import copy

def detect_time_column(df):
    common_headers = ['time', 'date', 'timestamp', 'datetime']

    for col in df.columns:
        if str(col).lower() in common_headers:
            return col

    # explicitly exclude numeric column types beforehand to prevent incorrectly parsing simple integers
    non_numeric_cols = df.select_dtypes(exclude=[np.number]).columns
    for col in non_numeric_cols:
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except Exception:
            continue

    raise ValueError("Could not automatically detect the time column.")

def load_data(lab_file, rt_file):
    lab_df = pd.read_excel(lab_file)
    rt_df = pd.read_excel(rt_file)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    return lab_df, rt_df, lab_time_col, rt_time_col

def align_data(lab_df, rt_df, lab_time_col, rt_time_col):
    # Drop NaNs in time columns
    lab_df = lab_df.dropna(subset=[lab_time_col]).copy()
    rt_df = rt_df.dropna(subset=[rt_time_col]).copy()

    # Convert to datetime if not already
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort both dataframes by time column
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Merge using pandas.merge_asof with direction='backward'
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    # Find all real-time columns to check for all-NaNs (which implies no match)
    rt_cols_to_check = [col for col in rt_df.columns if col != rt_time_col]

    # Selectively remove rows where no merge match was found
    if rt_cols_to_check:
        merged_df = merged_df.dropna(subset=rt_cols_to_check, how='all').reset_index(drop=True)

    # Impute missing values with forward fill, then backward fill
    merged_df = merged_df.ffill().bfill()

    return merged_df

def train_svr(X_train, y_train, X_val, y_val):
    param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto', 0.1, 0.01],
        'svr__kernel': ['rbf']
    }

    best_rmse = float('inf')
    best_model = None
    best_params = None

    for params in ParameterGrid(param_grid):
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('svr', SVR())
        ])
        pipeline.set_params(**params)
        pipeline.fit(X_train, y_train)

        preds = pipeline.predict(X_val)
        rmse = root_mean_squared_error(y_val, preds)

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = pipeline
            best_params = params

    print(f"Best SVR Params: {best_params}, Val RMSE: {best_rmse:.4f}")
    return best_model

def train_pls(X_train, y_train, X_val, y_val):
    max_components = min(X_train.shape[1], 10)
    param_grid = {
        'pls__n_components': range(1, max_components + 1)
    }

    best_rmse = float('inf')
    best_model = None
    best_params = None

    for params in ParameterGrid(param_grid):
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('pls', PLSRegression())
        ])
        pipeline.set_params(**params)
        pipeline.fit(X_train, y_train)

        preds = pipeline.predict(X_val).flatten()
        rmse = root_mean_squared_error(y_val, preds)

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = pipeline
            best_params = params

    print(f"Best PLS Params: {best_params}, Val RMSE: {best_rmse:.4f}")
    return best_model

def create_sequences(X, y, seq_length):
    xs = []
    ys = []
    for i in range(len(X) - seq_length):
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length])
    return np.array(xs), np.array(ys)

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.linear = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.linear(out[:, -1, :])
        return out

def train_lstm(X_train_df, y_train_df, X_val_df, y_val_df):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_df)
    X_val_scaled = scaler.transform(X_val_df)
    y_train = y_train_df.values
    y_val = y_val_df.values

    param_grid = {
        'hidden_size': [16, 32],
        'lr': [0.01, 0.001],
        'seq_length': [3, 5]
    }

    best_rmse = float('inf')
    best_model_state = None
    best_params = None
    best_scaler = scaler

    input_size = X_train_scaled.shape[1]

    for params in ParameterGrid(param_grid):
        seq_length = params['seq_length']

        # We need at least seq_length samples
        if len(X_train_scaled) <= seq_length or len(X_val_scaled) <= seq_length:
            continue

        X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train, seq_length)
        X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val, seq_length)

        X_train_t = torch.tensor(X_train_seq, dtype=torch.float32)
        y_train_t = torch.tensor(y_train_seq, dtype=torch.float32)
        X_val_t = torch.tensor(X_val_seq, dtype=torch.float32)
        y_val_t = torch.tensor(y_val_seq, dtype=torch.float32)

        model = LSTMModel(input_size, params['hidden_size'])
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=params['lr'])

        epochs = 100
        patience = 10
        no_improve = 0
        local_best_val_loss = float('inf')
        local_best_model_state = None

        for epoch in range(epochs):
            model.train()
            optimizer.zero_grad()
            out = model(X_train_t)
            loss = criterion(out.view(-1), y_train_t.view(-1))
            loss.backward()
            optimizer.step()

            model.eval()
            with torch.no_grad():
                val_out = model(X_val_t)
                val_loss = criterion(val_out.view(-1), y_val_t.view(-1)).item()

            if val_loss < local_best_val_loss:
                local_best_val_loss = val_loss
                local_best_model_state = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1

            if no_improve >= patience:
                break

        # Calculate RMSE using the best state for these hyperparams
        model.load_state_dict(local_best_model_state)
        model.eval()
        with torch.no_grad():
            val_preds = model(X_val_t).numpy().flatten()
            rmse = root_mean_squared_error(y_val_seq, val_preds)

        if rmse < best_rmse:
            best_rmse = rmse
            best_model_state = local_best_model_state
            best_params = params

    print(f"Best LSTM Params: {best_params}, Val RMSE: {best_rmse:.4f}")

    # Reconstruct the best model to return
    if best_params is not None:
        best_model = LSTMModel(input_size, best_params['hidden_size'])
        best_model.load_state_dict(best_model_state)
        return best_model, best_params, best_scaler
    else:
        return None, None, None

def split_and_select_features(merged_df, target_col, time_cols):
    # Ensure sequential data splitting: 70% train, 15% validation, 15% test
    n = len(merged_df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = merged_df.iloc[:train_end].copy()
    val_df = merged_df.iloc[train_end:val_end].copy()
    test_df = merged_df.iloc[val_end:].copy()

    # Strictly filter to numeric columns for correlation
    numeric_train_df = train_df.select_dtypes(include=[np.number])
    if target_col not in numeric_train_df.columns:
        raise ValueError(f"Target column '{target_col}' is not numeric.")

    # Feature selection: Pearson correlation with target > 0.1 strictly on training set
    correlations = numeric_train_df.corr()[target_col].abs()

    # Exclude target column and time columns from features
    potential_features = [col for col in correlations.index if col != target_col and col not in time_cols]
    selected_features = [col for col in potential_features if correlations[col] > 0.1]

    if not selected_features:
        print("Warning: No features with correlation > 0.1 found. Using all numeric features.")
        selected_features = potential_features

    return train_df, val_df, test_df, selected_features

def main():
    parser = argparse.ArgumentParser(description='Soft Sensing Pipeline')
    parser.add_argument('lab_data_file', type=str, help='Path to laboratory data file (.xlsx)')
    parser.add_argument('rt_data_file', type=str, help='Path to real-time data file (.xlsx)')
    parser.add_argument('-o', '--output', dest='output_file', type=str, required=True, help='Path to output file (.xlsx)')
    args = parser.parse_args()

    lab_df, rt_df, lab_time_col, rt_time_col = load_data(args.lab_data_file, args.rt_data_file)
    print(f"Loaded datasets. Lab time col: {lab_time_col}, RT time col: {rt_time_col}")

    merged_df = align_data(lab_df, rt_df, lab_time_col, rt_time_col)
    print(f"Aligned data. Merged shape: {merged_df.shape}")

    # Assume target column is the first non-time column in lab data
    lab_non_time_cols = [c for c in lab_df.columns if c != lab_time_col]
    if not lab_non_time_cols:
        raise ValueError("No target column found in lab data.")
    target_col = lab_non_time_cols[0]
    print(f"Target column: {target_col}")

    time_cols = [lab_time_col, rt_time_col]
    train_df, val_df, test_df, selected_features = split_and_select_features(merged_df, target_col, time_cols)
    print(f"Train size: {len(train_df)}, Val size: {len(val_df)}, Test size: {len(test_df)}")
    print(f"Selected features ({len(selected_features)}): {selected_features}")

    X_train = train_df[selected_features]
    y_train = train_df[target_col]
    X_val = val_df[selected_features]
    y_val = val_df[target_col]
    X_test = test_df[selected_features]
    y_test = test_df[target_col]

    print("Training SVR...")
    svr_model = train_svr(X_train, y_train, X_val, y_val)

    print("Training PLS...")
    pls_model = train_pls(X_train, y_train, X_val, y_val)

    print("Training LSTM...")
    lstm_model, lstm_params, lstm_scaler = train_lstm(X_train, y_train, X_val, y_val)

    print("\nEvaluating on Test Set...")
    results_df = test_df.copy()

    # SVR Predictions
    svr_preds = svr_model.predict(X_test)
    results_df['SVR_Predictions'] = svr_preds
    svr_rmse = root_mean_squared_error(y_test, svr_preds)
    print(f"SVR Test RMSE: {svr_rmse:.4f}")

    # PLS Predictions
    pls_preds = pls_model.predict(X_test).flatten()
    results_df['PLS_Predictions'] = pls_preds
    pls_rmse = root_mean_squared_error(y_test, pls_preds)
    print(f"PLS Test RMSE: {pls_rmse:.4f}")

    # LSTM Predictions
    lstm_preds = np.full(len(X_test), np.nan)
    if lstm_model is not None and lstm_params is not None:
        seq_length = lstm_params['seq_length']
        if len(X_test) > seq_length:
            X_test_scaled = lstm_scaler.transform(X_test)
            X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test.values, seq_length)
            X_test_t = torch.tensor(X_test_seq, dtype=torch.float32)

            lstm_model.eval()
            with torch.no_grad():
                preds = lstm_model(X_test_t).numpy().flatten()

            lstm_preds[seq_length:] = preds

            valid_lstm_idx = ~np.isnan(lstm_preds)
            lstm_rmse = root_mean_squared_error(y_test.values[valid_lstm_idx], lstm_preds[valid_lstm_idx])
            print(f"LSTM Test RMSE: {lstm_rmse:.4f}")
        else:
            print("Test set too small for LSTM sequence length.")

    results_df['LSTM_Predictions'] = lstm_preds

    # Save to output file
    results_df.to_excel(args.output_file, index=False)
    print(f"\nTest predictions saved to {args.output_file}")

if __name__ == '__main__':
    main()
