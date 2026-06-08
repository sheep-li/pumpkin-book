import argparse
import pandas as pd
import numpy as np
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.metrics import mean_squared_error

def detect_time_column(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    time_keywords = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        col_lower = str(col).lower()
        if any(kw in col_lower for kw in time_keywords):
            return col

    # Try parsing first 10 rows
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            try:
                pd.to_datetime(df[col].head(10))
                return col
            except (ValueError, TypeError):
                continue

    raise ValueError("Could not automatically detect time column.")

def load_and_align_data(lab_path, rt_path):
    lab_df = pd.read_excel(lab_path)
    rt_df = pd.read_excel(rt_path)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    print(f"Detected lab time column: {lab_time_col}")
    print(f"Detected rt time column: {rt_time_col}")

    # Convert to datetime and drop NaT
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort by time
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Align data
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Handle missing values
    merged_df = merged_df.ffill().bfill()

    return merged_df, lab_time_col

def split_data(df):
    # 70% train, 15% validation, 15% test
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    return train_df, val_df, test_df

def select_features(train_df, target_col, time_col):
    numeric_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()

    if target_col in numeric_cols:
        numeric_cols.remove(target_col)
    if time_col in numeric_cols:
        numeric_cols.remove(time_col)

    selected_features = []

    for col in numeric_cols:
        corr = train_df[col].corr(train_df[target_col])
        if pd.notna(corr) and abs(corr) > 0.1:
            selected_features.append(col)

    return selected_features

def optimize_svr(X_train, y_train, X_val, y_val):
    # Combine train and val for GridSearchCV with PredefinedSplit
    X_combined = np.vstack((X_train, X_val))
    y_combined = np.concatenate((y_train, y_val))

    test_fold = np.concatenate([
        np.full(X_train.shape[0], -1, dtype=int),
        np.full(X_val.shape[0], 0, dtype=int)
    ])

    ps = PredefinedSplit(test_fold)

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])

    param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto', 0.1, 0.01]
    }

    # Use standard 3-fold CV as fallback if validation set is too small
    cv = ps if len(X_val) > 0 else 3

    grid = GridSearchCV(pipeline, param_grid, cv=cv, scoring='neg_mean_squared_error')
    grid.fit(X_combined, y_combined)

    return grid.best_estimator_

def optimize_pls(X_train, y_train, X_val, y_val):
    X_combined = np.vstack((X_train, X_val))
    y_combined = np.concatenate((y_train, y_val))

    test_fold = np.concatenate([
        np.full(X_train.shape[0], -1, dtype=int),
        np.full(X_val.shape[0], 0, dtype=int)
    ])

    ps = PredefinedSplit(test_fold)

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])

    max_comp = min(X_combined.shape[1], X_combined.shape[0])
    max_comp = min(max_comp, 10) # limit to 10 for reasonable search

    param_grid = {
        'pls__n_components': list(range(1, max(2, max_comp + 1)))
    }

    cv = ps if len(X_val) > 0 else 3

    grid = GridSearchCV(pipeline, param_grid, cv=cv, scoring='neg_mean_squared_error')
    grid.fit(X_combined, y_combined)

    return grid.best_estimator_

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :]) # Take last step
        return out

def create_sequences(X, y, seq_length):
    xs, ys = [], []
    for i in range(len(X) - seq_length + 1):
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length - 1])
    return np.array(xs), np.array(ys)

def train_eval_lstm(X_train_seq, y_train_seq, X_val_seq, y_val_seq, input_size, hidden_size, lr, epochs=100):
    model = LSTMModel(input_size, hidden_size)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    X_tr = torch.tensor(X_train_seq, dtype=torch.float32)
    y_tr = torch.tensor(y_train_seq, dtype=torch.float32).view(-1, 1)

    X_v = torch.tensor(X_val_seq, dtype=torch.float32)
    y_v = torch.tensor(y_val_seq, dtype=torch.float32).view(-1, 1)

    best_val_loss = float('inf')
    best_model = None

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_tr)
        loss = criterion(outputs, y_tr)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_outputs = model(X_v)
            val_loss = criterion(val_outputs, y_v).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model = copy.deepcopy(model)

    return best_model, best_val_loss

def optimize_lstm(X_train, y_train, X_val, y_val):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # Grid search params
    seq_lengths = [3, 5]
    hidden_sizes = [16, 32]
    lrs = [0.01, 0.001]

    best_loss = float('inf')
    best_params = {}
    best_model = None
    best_scaler = scaler

    for seq_len in seq_lengths:
        if len(X_train) <= seq_len or len(X_val) <= seq_len:
            continue

        X_tr_seq, y_tr_seq = create_sequences(X_train_scaled, y_train, seq_len)
        X_v_seq, y_v_seq = create_sequences(X_val_scaled, y_val, seq_len)

        for hs in hidden_sizes:
            for lr in lrs:
                model, val_loss = train_eval_lstm(
                    X_tr_seq, y_tr_seq, X_v_seq, y_v_seq,
                    input_size=X_train_scaled.shape[1],
                    hidden_size=hs,
                    lr=lr,
                    epochs=50 # reduced for faster execution
                )

                if val_loss < best_loss:
                    best_loss = val_loss
                    best_model = model
                    best_params = {'seq_len': seq_len, 'hidden_size': hs, 'lr': lr}

    print(f"Best LSTM params: {best_params}")
    return best_model, best_scaler, best_params.get('seq_len', 3)

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Pipeline")
    parser.add_argument('lab_data', type=str, help="Path to laboratory data file (Excel)")
    parser.add_argument('rt_data', type=str, help="Path to real-time data file (Excel)")
    parser.add_argument('-o', '--output', type=str, required=True, help="Output Excel file path")
    parser.add_argument('-t', '--target', type=str, required=False, help="Target variable column name (defaults to 2nd column in lab data)")
    args = parser.parse_args()

    print("Loading and aligning data...")
    df, time_col = load_and_align_data(args.lab_data, args.rt_data)
    print(f"Data aligned. Shape: {df.shape}")

    target_col = args.target
    if target_col is None:
        lab_df = pd.read_excel(args.lab_data)
        lab_cols = list(lab_df.columns)
        if time_col in lab_cols:
            lab_cols.remove(time_col)
        target_col = lab_cols[0] # assuming first non-time column is the target
        print(f"Automatically selected target column: {target_col}")

    print("Splitting data...")
    train_df, val_df, test_df = split_data(df)
    print(f"Train size: {len(train_df)}, Val size: {len(val_df)}, Test size: {len(test_df)}")

    print("Selecting features...")
    selected_features = select_features(train_df, target_col, time_col)
    print(f"Selected {len(selected_features)} features: {selected_features}")

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    print("Optimizing SVR...")
    svr_model = optimize_svr(X_train, y_train, X_val, y_val)

    print("Optimizing PLS...")
    pls_model = optimize_pls(X_train, y_train, X_val, y_val)

    print("Optimizing LSTM...")
    lstm_model, lstm_scaler, lstm_seq_len = optimize_lstm(X_train, y_train, X_val, y_val)

    print("Evaluating models...")
    # SVR eval
    svr_preds = svr_model.predict(X_test)
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5

    # PLS eval
    pls_preds = pls_model.predict(X_test).flatten()
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    # LSTM eval
    X_test_scaled = lstm_scaler.transform(X_test)
    X_test_seq, _ = create_sequences(X_test_scaled, y_test, lstm_seq_len)

    if len(X_test_seq) > 0:
        lstm_model.eval()
        with torch.no_grad():
            lstm_preds_seq = lstm_model(torch.tensor(X_test_seq, dtype=torch.float32)).view(-1).numpy()

        lstm_preds = np.full(len(y_test), np.nan)
        lstm_preds[lstm_seq_len - 1:] = lstm_preds_seq

        valid_lstm_idx = ~np.isnan(lstm_preds)
        if valid_lstm_idx.sum() > 0:
            lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
        else:
            lstm_rmse = np.nan
    else:
        lstm_preds = np.full(len(y_test), np.nan)
        lstm_rmse = np.nan

    print(f"Test RMSE - SVR: {svr_rmse:.4f}, PLS: {pls_rmse:.4f}, LSTM: {lstm_rmse:.4f}")

    print("Saving results...")
    predictions_df = pd.DataFrame({
        'Timestamp': test_df[time_col].values,
        'True_Value': y_test,
        'SVR_Pred': svr_preds,
        'PLS_Pred': pls_preds,
        'LSTM_Pred': lstm_preds
    })

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output, engine='openpyxl') as writer:
        predictions_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Results successfully saved to {args.output}")

if __name__ == '__main__':
    main()
