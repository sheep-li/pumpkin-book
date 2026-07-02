import argparse
import pandas as pd
import numpy as np
import openpyxl
import torch
import torch.nn as nn
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import PredefinedSplit, GridSearchCV
import copy

def parse_args():
    parser = argparse.ArgumentParser(description="Soft sensing pipeline for lab and RT data")
    parser.add_argument('lab_data', type=str, help='Path to lab data .xlsx')
    parser.add_argument('rt_data', type=str, help='Path to real-time data .xlsx')
    parser.add_argument('-o', '--output', type=str, required=True, help='Output path for result .xlsx')
    return parser.parse_args()

def align_and_preprocess(lab_path, rt_path):
    lab_df = pd.read_excel(lab_path)
    rt_df = pd.read_excel(rt_path)

    # Detect time columns
    def get_time_col(df):
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                return col
            if any(kw in str(col).lower() for kw in ['time', 'date', 'timestamp', '时间', '日期']):
                try:
                    df[col] = pd.to_datetime(df[col])
                    return col
                except:
                    pass
        # Fallback to first column parsing
        for col in df.select_dtypes(exclude=['number']).columns:
             try:
                 df[col] = pd.to_datetime(df[col])
                 return col
             except:
                 pass
        raise ValueError("Could not detect time column")

    lab_time_col = get_time_col(lab_df)
    rt_time_col = get_time_col(rt_df)

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(rt_time_col)

    # Find target column (first numeric after time)
    target_col = None
    for col in lab_df.columns:
        if col != lab_time_col and pd.api.types.is_numeric_dtype(lab_df[col]):
            target_col = col
            break

    if target_col is None:
        raise ValueError("Could not find numeric target column in lab data")

    # Keep only time and target in lab_df
    lab_df = lab_df[[lab_time_col, target_col]]

    # Merge asof
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    # Drop rows where RT data couldn't be matched (all RT columns except merged time columns are NaN)
    rt_cols = [c for c in rt_df.columns if c != rt_time_col]
    merged_rt_cols = [c for c in merged_df.columns if c in rt_cols]
    if merged_rt_cols:
        merged_df = merged_df.dropna(subset=merged_rt_cols, how='all')

    # Forward/backward fill missing values in features
    merged_df = merged_df.ffill().bfill()

    # Feature selection using Pearson correlation
    # Keep only numeric columns for feature selection
    numeric_merged = merged_df.select_dtypes(include=[np.number])
    feature_cols = [c for c in numeric_merged.columns if c != target_col]

    if not feature_cols:
         raise ValueError("No numeric feature columns found from RT data")

    correlations = []
    for col in feature_cols:
        corr = numeric_merged[target_col].corr(numeric_merged[col])
        if not np.isnan(corr):
            correlations.append((col, abs(corr)))

    # Sort and pick top features (e.g. up to 10 for simplicity, or just keep those with corr > 0.1)
    # Here we just keep top 10 if there are many, or all if few.
    correlations.sort(key=lambda x: x[1], reverse=True)
    selected_features = [c[0] for c in correlations[:min(10, len(correlations))] if c[1] > 0.05]

    if not selected_features:
        # Fallback to all if correlations are very low
        selected_features = feature_cols

    X = merged_df[selected_features].values
    y = merged_df[target_col].values
    timestamps = merged_df[lab_time_col].values

    return X, y, timestamps, selected_features

def split_data(X, y):
    n = len(X)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    X_train = X[:train_end]
    y_train = y[:train_end]

    X_val = X[train_end:val_end]
    y_val = y[train_end:val_end]

    X_test = X[val_end:]
    y_test = y[val_end:]

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)

def train_svr(X_train, y_train, X_val, y_val):
    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))

    # -1 for train, 0 for val in PredefinedSplit
    test_fold = np.concatenate((-1 * np.ones(len(X_train)), np.zeros(len(X_val))))
    ps = PredefinedSplit(test_fold)

    # Fallback to 3-fold if validation set is too small
    cv_strategy = ps if len(np.unique(test_fold)) > 1 and len(X_val) > 0 else 3

    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])

    param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto', 0.1, 0.01],
        'svr__epsilon': [0.01, 0.1, 0.2]
    }

    grid = GridSearchCV(pipe, param_grid, cv=cv_strategy, scoring='neg_mean_squared_error', n_jobs=-1)
    grid.fit(X_train_val, y_train_val)
    return grid.best_estimator_

def train_pls(X_train, y_train, X_val, y_val):
    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))

    test_fold = np.concatenate((-1 * np.ones(len(X_train)), np.zeros(len(X_val))))
    ps = PredefinedSplit(test_fold)
    cv_strategy = ps if len(np.unique(test_fold)) > 1 and len(X_val) > 0 else 3

    max_components = min(X_train.shape[1], X_train.shape[0])

    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])

    param_grid = {
        'pls__n_components': range(1, max_components + 1)
    }

    grid = GridSearchCV(pipe, param_grid, cv=cv_strategy, scoring='neg_mean_squared_error', n_jobs=-1)
    grid.fit(X_train_val, y_train_val)
    return grid.best_estimator_

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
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

def train_lstm(X_train, y_train, X_val, y_val, seq_length=5):
    # Scale data for LSTM manually
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train_scaled = scaler_X.fit_transform(X_train)
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()

    X_val_scaled = scaler_X.transform(X_val)
    y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1)).flatten()

    X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train_scaled, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val_scaled, seq_length)

    if len(X_train_seq) == 0:
         return None, None, None, seq_length # Handle edge case of very small data

    X_train_t = torch.tensor(X_train_seq, dtype=torch.float32)
    y_train_t = torch.tensor(y_train_seq, dtype=torch.float32).view(-1, 1)
    X_val_t = torch.tensor(X_val_seq, dtype=torch.float32)
    y_val_t = torch.tensor(y_val_seq, dtype=torch.float32).view(-1, 1)

    model = LSTMModel(input_size=X_train.shape[1], hidden_size=32)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    epochs = 100
    best_val_loss = float('inf')
    best_model = None
    patience = 10
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train_t)
        loss = criterion(outputs.view(-1), y_train_t.view(-1))
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            if len(X_val_t) > 0:
                val_outputs = model(X_val_t)
                val_loss = criterion(val_outputs.view(-1), y_val_t.view(-1)).item()
            else:
                val_loss = loss.item() # Fallback if no val sequences

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    model.load_state_dict(best_model)
    return model, scaler_X, scaler_y, seq_length

def main():
    args = parse_args()

    # 1. Align and Preprocess
    X, y, timestamps, selected_features = align_and_preprocess(args.lab_data, args.rt_data)

    # 2. Split Data
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = split_data(X, y)

    n_test = len(X_test)
    if n_test == 0:
        print("Not enough data to create a test set.")
        return

    # 3. Train Models
    print("Training SVR...")
    svr_model = train_svr(X_train, y_train, X_val, y_val)

    print("Training PLS...")
    pls_model = train_pls(X_train, y_train, X_val, y_val)

    print("Training LSTM...")
    seq_length = 5
    lstm_model, scaler_X, scaler_y, actual_seq_len = train_lstm(X_train, y_train, X_val, y_val, seq_length=seq_length)

    # 4. Evaluate on Test Set
    y_test_pred_svr = svr_model.predict(X_test)
    y_test_pred_pls = pls_model.predict(X_test).flatten()

    y_test_pred_lstm = np.full(n_test, np.nan)
    if lstm_model is not None and n_test >= actual_seq_len:
        # We need the last part of validation data to make sequences for the start of test data
        # To simplify, we'll just evaluate on what we can form sequences from within the test set
        # OR we can prepend some val data. Let's prepend val data so we get predictions for all test points.
        X_test_extended = np.vstack((X_val[-(actual_seq_len-1):], X_test)) if actual_seq_len > 1 and len(X_val) >= actual_seq_len-1 else X_test
        X_test_scaled = scaler_X.transform(X_test_extended)

        # We dummy y_test_extended just for create_sequences, we won't use the generated ys here
        y_test_extended = np.zeros(len(X_test_extended))

        X_test_seq, _ = create_sequences(X_test_scaled, y_test_extended, actual_seq_len)

        if len(X_test_seq) > 0:
            lstm_model.eval()
            with torch.no_grad():
                X_test_t = torch.tensor(X_test_seq, dtype=torch.float32)
                lstm_preds_scaled = lstm_model(X_test_t).numpy().flatten()
                lstm_preds = scaler_y.inverse_transform(lstm_preds_scaled.reshape(-1, 1)).flatten()

                # Assign to corresponding positions.
                # If we prepended correctly, len(lstm_preds) should equal n_test
                # If not (e.g. val was too small), we pad with NaNs at the beginning
                if len(lstm_preds) == n_test:
                    y_test_pred_lstm = lstm_preds
                else:
                    padding = n_test - len(lstm_preds)
                    y_test_pred_lstm[padding:] = lstm_preds

    # Calculate RMSE
    rmse_svr = mean_squared_error(y_test, y_test_pred_svr) ** 0.5
    rmse_pls = mean_squared_error(y_test, y_test_pred_pls) ** 0.5

    valid_lstm_idx = ~np.isnan(y_test_pred_lstm)
    if valid_lstm_idx.sum() > 0:
        rmse_lstm = mean_squared_error(y_test[valid_lstm_idx], y_test_pred_lstm[valid_lstm_idx]) ** 0.5
    else:
        rmse_lstm = np.nan

    print(f"Test RMSE - SVR: {rmse_svr:.4f}, PLS: {rmse_pls:.4f}, LSTM: {rmse_lstm:.4f}")

    # 5. Export to Excel
    test_timestamps = timestamps[-n_test:]

    df_preds = pd.DataFrame({
        'Timestamp': test_timestamps,
        'True_Value': y_test,
        'SVR_Pred': y_test_pred_svr,
        'PLS_Pred': y_test_pred_pls,
        'LSTM_Pred': y_test_pred_lstm
    })

    df_metrics = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [rmse_svr, rmse_pls, rmse_lstm]
    })

    with pd.ExcelWriter(args.output) as writer:
        df_preds.to_excel(writer, sheet_name='Predictions', index=False)
        df_metrics.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Results saved to {args.output}")

if __name__ == '__main__':
    main()
