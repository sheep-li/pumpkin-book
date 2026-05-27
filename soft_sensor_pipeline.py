import argparse
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import PredefinedSplit, GridSearchCV
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
import torch.optim as optim
import copy

def detect_time_column(df):
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    # Check by name
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # Check by parsing first 10 rows
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except Exception:
            continue
    raise ValueError("Could not automatically detect time column.")

def load_and_align_data(lab_path, rt_path):
    lab_df = pd.read_excel(lab_path)
    rt_df = pd.read_excel(rt_path)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df.dropna(subset=[lab_time_col], inplace=True)
    rt_df.dropna(subset=[rt_time_col], inplace=True)

    lab_df.sort_values(by=lab_time_col, inplace=True)
    rt_df.sort_values(by=rt_time_col, inplace=True)

    # Save original columns to drop unaligned rows later
    rt_cols = [c for c in rt_df.columns if c != rt_time_col]

    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Determine the column names in merged_df that correspond to rt_cols
    rt_cols_to_check = []
    for col in rt_cols:
        if col in lab_df.columns:
            rt_cols_to_check.append(col + '_rt')
        else:
            rt_cols_to_check.append(col)

    if len(rt_cols_to_check) > 0:
        merged_df.dropna(subset=rt_cols_to_check, how='all', inplace=True)

    return merged_df, lab_time_col

def main():
    parser = argparse.ArgumentParser(description="Soft Sensor Machine Learning Pipeline")
    parser.add_argument("lab_data", help="Path to laboratory data file (.xlsx)")
    parser.add_argument("rt_data", help="Path to real-time data file (.xlsx)")
    parser.add_argument("-o", "--output", default="output.xlsx", help="Path to output file (.xlsx)")
    args = parser.parse_args()

    # Data Loading & Alignment
    aligned_df, time_col = load_and_align_data(args.lab_data, args.rt_data)
    print(f"Aligned Data Shape: {aligned_df.shape}")

    # Identify target column: assuming it's the non-time column from lab_df
    lab_df_cols = pd.read_excel(args.lab_data, nrows=0).columns
    target_cols = [c for c in lab_df_cols if c not in [time_col, detect_time_column(pd.read_excel(args.lab_data, nrows=1))]]
    # fallback if target inference fails
    target_col = target_cols[0] if len(target_cols) > 0 else 'target_variable'

    if target_col not in aligned_df.columns:
        raise ValueError(f"Target column '{target_col}' not found in aligned dataframe.")

    # Data Splitting (70% train, 15% val, 15% test) sequentially
    n_samples = len(aligned_df)
    train_end = int(n_samples * 0.7)
    val_end = int(n_samples * 0.85)

    train_df = aligned_df.iloc[:train_end].copy()
    val_df = aligned_df.iloc[train_end:val_end].copy()
    test_df = aligned_df.iloc[val_end:].copy()

    print(f"Train/Val/Test Split: {len(train_df)} / {len(val_df)} / {len(test_df)}")

    # Feature Selection on Training Set (Pearson Correlation > 0.1)
    numeric_train = train_df.select_dtypes(include=[np.number])
    if target_col not in numeric_train.columns:
        raise ValueError(f"Target column '{target_col}' is not numeric.")

    correlations = numeric_train.corr()[target_col].abs()
    # Exclude target itself and select features
    selected_features = correlations[(correlations > 0.1) & (correlations.index != target_col)].index.tolist()

    print(f"Selected Features based on Train set: {selected_features}")

    if len(selected_features) == 0:
        raise ValueError("No features selected (all correlations <= 0.1).")

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    test_times = test_df[time_col].values

    # PredefinedSplit for validation set tuning
    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))
    test_fold = np.concatenate((np.full(len(X_train), -1), np.zeros(len(X_val))))
    ps = PredefinedSplit(test_fold)
    # fallback cv if val is empty (though it shouldn't be with proper splits)
    cv = ps if len(X_val) > 0 else 3

    # ==========================
    # 1. SVR
    # ==========================
    svr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto', 0.1, 1],
        'svr__kernel': ['rbf', 'linear']
    }
    svr_grid = GridSearchCV(svr_pipeline, svr_param_grid, cv=cv, scoring='neg_mean_squared_error', n_jobs=-1)
    svr_grid.fit(X_train_val, y_train_val)
    svr_best = svr_grid.best_estimator_
    svr_preds = svr_best.predict(X_test)
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5
    print(f"SVR Test RMSE: {svr_rmse:.4f}")

    # ==========================
    # 2. PLS
    # ==========================
    pls_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    n_features = X_train_val.shape[1]
    n_samples_train = X_train_val.shape[0]
    max_components = min(n_features, n_samples_train, 5) # limit to 5 or less
    pls_param_grid = {
        'pls__n_components': range(1, max_components + 1)
    }
    pls_grid = GridSearchCV(pls_pipeline, pls_param_grid, cv=cv, scoring='neg_mean_squared_error', n_jobs=-1)
    pls_grid.fit(X_train_val, y_train_val)
    pls_best = pls_grid.best_estimator_
    pls_preds = pls_best.predict(X_test).flatten()
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5
    print(f"PLS Test RMSE: {pls_rmse:.4f}")

    # ==========================
    # 3. LSTM (PyTorch)
    # ==========================
    # Standardize data for LSTM
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train_scaled = scaler_X.fit_transform(X_train)
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()

    X_val_scaled = scaler_X.transform(X_val)
    y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1)).flatten()

    X_test_scaled = scaler_X.transform(X_test)
    y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).flatten()

    def create_sequences(X, y, seq_length):
        xs, ys = [], []
        for i in range(len(X) - seq_length + 1):
            xs.append(X[i:(i + seq_length)])
            ys.append(y[i + seq_length - 1])
        return np.array(xs), np.array(ys)

    class SimpleLSTM(nn.Module):
        def __init__(self, input_size, hidden_size, num_layers=1):
            super(SimpleLSTM, self).__init__()
            self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
            self.fc = nn.Linear(hidden_size, 1)
        def forward(self, x):
            out, _ = self.lstm(x)
            out = self.fc(out[:, -1, :])
            return out

    seq_length = 2 # small sequence length due to mock data size
    if len(X_train) >= seq_length:
        X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train_scaled, seq_length)
        X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val_scaled, seq_length)
        X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test_scaled, seq_length)

        # Train LSTM
        input_size = len(selected_features)
        hidden_size = 16
        epochs = 50
        learning_rate = 0.01

        model = SimpleLSTM(input_size, hidden_size)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)

        best_val_loss = float('inf')
        best_model_wts = copy.deepcopy(model.state_dict())

        # Tensors
        X_tr_t = torch.tensor(X_train_seq, dtype=torch.float32)
        y_tr_t = torch.tensor(y_train_seq, dtype=torch.float32)
        X_va_t = torch.tensor(X_val_seq, dtype=torch.float32) if len(X_val_seq)>0 else None
        y_va_t = torch.tensor(y_val_seq, dtype=torch.float32) if len(y_val_seq)>0 else None

        for epoch in range(epochs):
            model.train()
            optimizer.zero_grad()
            outputs = model(X_tr_t)
            loss = criterion(outputs.view(-1), y_tr_t.view(-1))
            loss.backward()
            optimizer.step()

            if X_va_t is not None:
                model.eval()
                with torch.no_grad():
                    val_outputs = model(X_va_t)
                    val_loss = criterion(val_outputs.view(-1), y_va_t.view(-1))
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_model_wts = copy.deepcopy(model.state_dict())

        model.load_state_dict(best_model_wts)
        model.eval()
        with torch.no_grad():
            if len(X_test_seq) > 0:
                X_te_t = torch.tensor(X_test_seq, dtype=torch.float32)
                lstm_preds_scaled = model(X_te_t).numpy()
                lstm_preds_raw = scaler_y.inverse_transform(lstm_preds_scaled).flatten()

                # pad initial sequence length
                lstm_preds = np.full(len(y_test), np.nan)
                lstm_preds[seq_length-1:] = lstm_preds_raw
            else:
                lstm_preds = np.full(len(y_test), np.nan)
    else:
        lstm_preds = np.full(len(y_test), np.nan)

    valid_lstm_idx = ~np.isnan(lstm_preds)
    if valid_lstm_idx.sum() > 0:
        lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        lstm_rmse = np.nan

    print(f"LSTM Test RMSE: {lstm_rmse:.4f}")

    # Save results
    predictions_df = pd.DataFrame({
        'Timestamp': test_times,
        'True_Target': y_test,
        'SVR_Pred': svr_preds,
        'PLS_Pred': pls_preds,
        'LSTM_Pred': lstm_preds
    })

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output) as writer:
        predictions_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Results saved to {args.output}")

if __name__ == "__main__":
    main()
