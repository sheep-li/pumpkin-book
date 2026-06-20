import argparse
import pandas as pd
import numpy as np
import copy
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import PredefinedSplit, GridSearchCV
from sklearn.pipeline import Pipeline
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# --- Argument Parsing ---
def parse_args():
    parser = argparse.ArgumentParser(description="Soft Sensor Pipeline")
    parser.add_argument("lab_data_file", help="Path to laboratory data xlsx file")
    parser.add_argument("rt_data_file", help="Path to real-time data xlsx file")
    parser.add_argument("-o", "--output_file", default="output.xlsx", help="Path to output xlsx file")
    return parser.parse_args()

# --- Data Alignment ---
def get_time_col(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
    # Fallback to string matching
    for col in df.columns:
        if any(substr in str(col).lower() for substr in ['time', 'date', 'timestamp', '时间', '日期']):
            try:
                # Test parse first 10 rows
                pd.to_datetime(df[col].head(10))
                return col
            except:
                pass
    raise ValueError("Could not find a time column")

def align_data(lab_file, rt_file):
    lab_df = pd.read_excel(lab_file)
    rt_df = pd.read_excel(rt_file)

    lab_time_col = get_time_col(lab_df)
    rt_time_col = get_time_col(rt_df)

    # Ensure datetime type
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Drop missing times and sort
    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(rt_time_col)

    # Identify target (first numeric col after time in lab_df)
    target_col = None
    for col in lab_df.columns:
        if col != lab_time_col and pd.api.types.is_numeric_dtype(lab_df[col]):
            target_col = col
            break
    if not target_col:
        raise ValueError("Could not find a numeric target column in laboratory data.")

    # Merge asof
    merged_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col,
                              direction='backward', suffixes=('', '_rt'))

    # Keep only relevant rows where RT data matched
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]
    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    # Forward/backward fill for missing values
    merged_df = merged_df.ffill().bfill()

    return merged_df, lab_time_col, target_col

# --- PyTorch LSTM Model ---
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def create_sequences(X, y, seq_length):
    xs, ys = [], []
    for i in range(len(X) - seq_length + 1):
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length - 1])
    return np.array(xs), np.array(ys)

def train_lstm_grid_search(X_train_scaled, y_train, X_val_scaled, y_val, seq_length=3):
    X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val, seq_length)

    if len(X_train_seq) == 0 or len(X_val_seq) == 0:
        print("Dataset too small for LSTM with sequence length", seq_length)
        return None, None

    X_train_t = torch.tensor(X_train_seq, dtype=torch.float32)
    y_train_t = torch.tensor(y_train_seq, dtype=torch.float32).view(-1, 1)
    X_val_t = torch.tensor(X_val_seq, dtype=torch.float32)
    y_val_t = torch.tensor(y_val_seq, dtype=torch.float32).view(-1, 1)

    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=16, shuffle=False)

    hidden_sizes = [16, 32]
    lrs = [0.01, 0.001]
    epochs = 50
    patience = 5

    best_loss = float('inf')
    best_model = None
    best_hidden = None
    input_size = X_train_seq.shape[2]

    criterion = nn.MSELoss()

    for hidden_size in hidden_sizes:
        for lr in lrs:
            model = LSTMModel(input_size, hidden_size)
            optimizer = optim.Adam(model.parameters(), lr=lr)

            patience_counter = 0
            current_best_val_loss = float('inf')
            current_best_model_state = None

            for epoch in range(epochs):
                model.train()
                for batch_x, batch_y in train_loader:
                    optimizer.zero_grad()
                    out = model(batch_x)
                    loss = criterion(out.view(-1), batch_y.view(-1))
                    loss.backward()
                    optimizer.step()

                model.eval()
                with torch.no_grad():
                    val_out = model(X_val_t)
                    val_loss = criterion(val_out.view(-1), y_val_t.view(-1)).item()

                if val_loss < current_best_val_loss:
                    current_best_val_loss = val_loss
                    current_best_model_state = copy.deepcopy(model.state_dict())
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        break

            if current_best_val_loss < best_loss:
                best_loss = current_best_val_loss
                best_model = LSTMModel(input_size, hidden_size)
                best_model.load_state_dict(current_best_model_state)
                best_hidden = hidden_size

    return best_model, seq_length

# --- Main Pipeline ---
def main():
    args = parse_args()

    df, time_col, target_col = align_data(args.lab_data_file, args.rt_data_file)
    print(f"Aligned Data Rows: {len(df)}, Time Col: {time_col}, Target: {target_col}")

    # Extract Numeric Features only
    feature_cols = [c for c in df.columns if c not in [time_col, target_col] and pd.api.types.is_numeric_dtype(df[c])]

    # Train/Val/Test Split (Sequential)
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    if len(train_df) == 0 or len(val_df) == 0 or len(test_df) == 0:
        raise ValueError("Not enough data to split into train/val/test")

    print(f"Data Split - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    # Feature Selection on Training Set
    corr_threshold = 0.1
    selected_features = []
    for col in feature_cols:
        corr = train_df[col].corr(train_df[target_col])
        if pd.notna(corr) and abs(corr) > corr_threshold:
            selected_features.append(col)

    if not selected_features:
        print("Warning: No features selected. Using all numeric features.")
        selected_features = feature_cols

    print(f"Selected {len(selected_features)} features.")

    # Prepare Data
    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    # Predefined Split for Sklearn Tuning
    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))
    test_fold = np.concatenate(([-1]*len(X_train), [0]*len(X_val)))
    ps = PredefinedSplit(test_fold)

    # Scale Data (StandardScaler)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    X_train_val_scaled = scaler.transform(X_train_val)

    # Ensure validation split exists and has elements for sklearn, else fallback to cv=2
    cv_strategy = ps if len(X_val) > 0 and len(np.unique(test_fold)) > 1 else 2

    print("Training SVR...")
    svr = SVR()
    svr_params = {'C': [0.1, 1, 10], 'gamma': ['scale', 'auto', 0.1]}
    svr_gs = GridSearchCV(svr, svr_params, cv=cv_strategy, scoring='neg_mean_squared_error')
    svr_gs.fit(X_train_val_scaled, y_train_val)
    svr_best = svr_gs.best_estimator_

    print("Training PLS...")
    pls = PLSRegression()
    max_components = min(X_train_val_scaled.shape[1], X_train_val_scaled.shape[0])
    pls_params = {'n_components': range(1, min(10, max_components + 1))}
    pls_gs = GridSearchCV(pls, pls_params, cv=cv_strategy, scoring='neg_mean_squared_error')
    pls_gs.fit(X_train_val_scaled, y_train_val)
    pls_best = pls_gs.best_estimator_

    print("Training LSTM...")
    lstm_model, seq_length = train_lstm_grid_search(X_train_scaled, y_train, X_val_scaled, y_val)

    # --- Predictions on Test Set ---
    print("Evaluating models...")
    svr_preds = svr_best.predict(X_test_scaled)
    pls_preds = pls_best.predict(X_test_scaled).flatten()

    lstm_preds = np.full(len(X_test_scaled), np.nan)
    if lstm_model is not None:
        X_test_seq, _ = create_sequences(X_test_scaled, y_test, seq_length)
        if len(X_test_seq) > 0:
            lstm_model.eval()
            with torch.no_grad():
                preds_t = lstm_model(torch.tensor(X_test_seq, dtype=torch.float32))
                preds = preds_t.view(-1).numpy()
                lstm_preds[seq_length - 1:] = preds

    # --- Calculate Metrics ---
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    valid_lstm_idx = ~np.isnan(lstm_preds)
    if valid_lstm_idx.sum() > 0:
        lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        lstm_rmse = np.nan

    print(f"Test RMSE - SVR: {svr_rmse:.4f}, PLS: {pls_rmse:.4f}, LSTM: {lstm_rmse:.4f}")

    # --- Save Output ---
    output_df = pd.DataFrame({
        'Time': test_df[time_col].values,
        'True_Target': y_test,
        'SVR_Pred': svr_preds,
        'PLS_Pred': pls_preds,
        'LSTM_Pred': lstm_preds
    })

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output_file) as writer:
        output_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Saved results to {args.output_file}")

if __name__ == "__main__":
    main()
