import argparse
import pandas as pd
import numpy as np
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_squared_error
import os

def parse_args():
    parser = argparse.ArgumentParser(description="Soft Sensor Pipeline for aligning and modeling laboratory and real-time data.")
    parser.add_argument("lab_data", help="Path to the laboratory data .xlsx file")
    parser.add_argument("rt_data", help="Path to the real-time data .xlsx file")
    parser.add_argument("-o", "--output", default="output_results.xlsx", help="Path to the output .xlsx file (default: output_results.xlsx)")
    return parser.parse_args()

def detect_time_col(df):
    for col in df.columns:
        if str(col).lower() in ['time', 'date', 'timestamp', 'datetime']:
            return col
    # Try parsing first 10 rows
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except Exception:
            pass
    raise ValueError("Could not automatically detect time column")

def align_data(lab_df, rt_df):
    lab_time_col = detect_time_col(lab_df)
    rt_time_col = detect_time_col(rt_df)

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    merged_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='backward')
    merged_df = merged_df.dropna(subset=[rt_time_col]).reset_index(drop=True)
    return merged_df, lab_time_col

def split_data(df, target_col):
    n = len(df)
    train_size = int(n * 0.7)
    val_size = int(n * 0.15)

    train_df = df.iloc[:train_size]
    val_df = df.iloc[train_size:train_size+val_size]
    test_df = df.iloc[train_size+val_size:]

    return train_df, val_df, test_df

def feature_selection(train_df, target_col, time_cols):
    numeric_df = train_df.select_dtypes(include=[np.number])
    if target_col not in numeric_df.columns:
        raise ValueError("Target column must be numeric.")

    correlations = numeric_df.corr()[target_col].abs()
    # Filter features: absolute correlation > 0.1 and drop target and time cols
    selected_features = []
    for col, corr in correlations.items():
        if col != target_col and col not in time_cols and corr > 0.1:
            selected_features.append(col)

    return selected_features

def train_svr(X_train, y_train, X_val, y_val):
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__epsilon': [0.01, 0.1, 1]
    }
    # For simplicity, combine train and val for GridSearchCV, or use PredefinedSplit.
    # To strictly use val for tuning without cross-validation over train+val, we can manually evaluate
    best_model = None
    best_score = float('inf')

    for C in param_grid['svr__C']:
        for epsilon in param_grid['svr__epsilon']:
            model = Pipeline([('scaler', StandardScaler()), ('svr', SVR(C=C, epsilon=epsilon))])
            model.fit(X_train, y_train)
            preds = model.predict(X_val)
            rmse = np.sqrt(mean_squared_error(y_val, preds))
            if rmse < best_score:
                best_score = rmse
                best_model = model
    return best_model

def train_pls(X_train, y_train, X_val, y_val):
    max_components = min(X_train.shape[1], 10)
    best_model = None
    best_score = float('inf')

    for n_components in range(1, max_components + 1):
        model = Pipeline([
            ('scaler', StandardScaler()),
            ('pls', PLSRegression(n_components=n_components))
        ])
        model.fit(X_train, y_train)
        preds = model.predict(X_val).flatten()
        rmse = np.sqrt(mean_squared_error(y_val, preds))
        if rmse < best_score:
            best_score = rmse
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
    xs = []
    ys = []
    for i in range(len(X) - seq_length + 1):
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length - 1])
    return np.array(xs), np.array(ys)

def train_lstm(X_train, y_train, X_val, y_val):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    seq_lengths = [3, 5]
    hidden_sizes = [16, 32]
    learning_rates = [0.01, 0.001]

    best_model_state = None
    best_score = float('inf')
    best_seq_length = None
    best_scaler = scaler

    for seq_length in seq_lengths:
        if len(X_train_scaled) < seq_length or len(X_val_scaled) < seq_length:
            continue

        X_tr_seq, y_tr_seq = create_sequences(X_train_scaled, y_train, seq_length)
        X_v_seq, y_v_seq = create_sequences(X_val_scaled, y_val, seq_length)

        train_dataset = TensorDataset(torch.tensor(X_tr_seq, dtype=torch.float32), torch.tensor(y_tr_seq, dtype=torch.float32))
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=False)

        for hidden_size in hidden_sizes:
            for lr in learning_rates:
                model = LSTMModel(input_size=X_train.shape[1], hidden_size=hidden_size)
                criterion = nn.MSELoss()
                optimizer = optim.Adam(model.parameters(), lr=lr)

                epochs = 50
                for epoch in range(epochs):
                    model.train()
                    for batch_X, batch_y in train_loader:
                        optimizer.zero_grad()
                        outputs = model(batch_X)
                        loss = criterion(outputs.view(-1), batch_y.view(-1))
                        loss.backward()
                        optimizer.step()

                model.eval()
                with torch.no_grad():
                    val_outputs = model(torch.tensor(X_v_seq, dtype=torch.float32))
                    val_loss = criterion(val_outputs.view(-1), torch.tensor(y_v_seq, dtype=torch.float32).view(-1)).item()
                    val_rmse = np.sqrt(val_loss)

                    if val_rmse < best_score:
                        best_score = val_rmse
                        best_model_state = copy.deepcopy(model.state_dict())
                        best_seq_length = seq_length
                        best_hidden_size = hidden_size

    if best_model_state is None:
        return None, None, None

    best_model = LSTMModel(input_size=X_train.shape[1], hidden_size=best_hidden_size)
    best_model.load_state_dict(best_model_state)
    return best_model, best_seq_length, best_scaler

def main():
    args = parse_args()
    print(f"Loading data...")
    lab_df = pd.read_excel(args.lab_data)
    rt_df = pd.read_excel(args.rt_data)

    # Assume target is the first non-time column in lab_df
    lab_time_col = detect_time_col(lab_df)
    target_cols = [c for c in lab_df.columns if c != lab_time_col]
    if not target_cols:
        raise ValueError("No target column found in lab data.")
    target_col = target_cols[0]

    print(f"Aligning data...")
    merged_df, time_col = align_data(lab_df, rt_df)
    rt_time_col = detect_time_col(rt_df)

    print(f"Aligned data shape: {merged_df.shape}")

    print(f"Splitting data...")
    train_df, val_df, test_df = split_data(merged_df, target_col)

    print(f"Feature selection...")
    selected_features = feature_selection(train_df, target_col, [time_col, rt_time_col])
    print(f"Selected features: {selected_features}")

    if not selected_features:
        raise ValueError("No features selected (all correlations <= 0.1).")

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    print(f"Training models and optimizing hyperparameters...")
    svr_model = train_svr(X_train, y_train, X_val, y_val)
    pls_model = train_pls(X_train, y_train, X_val, y_val)
    lstm_model, lstm_seq_length, lstm_scaler = train_lstm(X_train, y_train, X_val, y_val)

    print("Evaluating models on test set...")

    # SVR Predictions
    svr_preds = svr_model.predict(X_test)
    svr_rmse = np.sqrt(mean_squared_error(y_test, svr_preds))

    # PLS Predictions
    pls_preds = pls_model.predict(X_test).flatten()
    pls_rmse = np.sqrt(mean_squared_error(y_test, pls_preds))

    # LSTM Predictions
    lstm_preds = np.full(len(y_test), np.nan)
    if lstm_model is not None and len(X_test) >= lstm_seq_length:
        X_test_scaled = lstm_scaler.transform(X_test)
        X_te_seq, y_te_seq = create_sequences(X_test_scaled, y_test, lstm_seq_length)
        lstm_model.eval()
        with torch.no_grad():
            out = lstm_model(torch.tensor(X_te_seq, dtype=torch.float32))
            lstm_preds_seq = out.view(-1).numpy()
            # Pad the beginning with NaNs for the sequence length offset
            lstm_preds[lstm_seq_length - 1:] = lstm_preds_seq

        valid_lstm_idx = ~np.isnan(lstm_preds)
        lstm_rmse = np.sqrt(mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]))
    else:
        lstm_rmse = np.nan

    print(f"SVR RMSE: {svr_rmse:.4f}")
    print(f"PLS RMSE: {pls_rmse:.4f}")
    print(f"LSTM RMSE: {lstm_rmse:.4f}")

    print(f"Writing results to {args.output}...")

    # Prepare results dataframe
    results_df = test_df.copy().reset_index(drop=True)
    results_df['SVR_Pred'] = svr_preds
    results_df['PLS_Pred'] = pls_preds
    results_df['LSTM_Pred'] = lstm_preds

    # Create metrics dataframe
    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    # Write to excel with multiple sheets
    with pd.ExcelWriter(args.output, engine='openpyxl') as writer:
        results_df.to_excel(writer, sheet_name='Test_Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Test_Metrics', index=False)

    print("Pipeline completed successfully.")

if __name__ == '__main__':
    main()
