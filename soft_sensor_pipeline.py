import argparse
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
import torch.optim as optim
import copy

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        # Take the output of the last time step
        out = self.fc(out[:, -1, :])
        return out

def create_sequences(data_x, data_y, seq_length):
    xs = []
    ys = []
    for i in range(len(data_x) - seq_length + 1):
        xs.append(data_x[i:(i + seq_length)])
        ys.append(data_y[i + seq_length - 1])
    return np.array(xs), np.array(ys)

def train_lstm(X_train_seq, y_train_seq, X_val_seq, y_val_seq, hidden_size, lr, epochs=500, patience=20):
    model = LSTMModel(input_size=X_train_seq.shape[2], hidden_size=hidden_size)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    X_train_t = torch.tensor(X_train_seq, dtype=torch.float32)
    y_train_t = torch.tensor(y_train_seq, dtype=torch.float32)
    X_val_t = torch.tensor(X_val_seq, dtype=torch.float32)
    y_val_t = torch.tensor(y_val_seq, dtype=torch.float32)

    best_val_loss = float('inf')
    best_model_wts = copy.deepcopy(model.state_dict())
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
            val_outputs = model(X_val_t)
            val_loss = criterion(val_outputs.view(-1), y_val_t.view(-1)).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_wts = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            break

    model.load_state_dict(best_model_wts)
    return model, best_val_loss

def find_time_column(df):
    """Attempt to detect time column based on name or type."""
    common_names = ['time', 'date', 'timestamp', '时间', '日期']

    # 1. Check by name
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # 2. Check by parsing first 10 rows (excluding purely numeric columns to prevent integer parsing as time)
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except:
            pass

    raise ValueError("Could not automatically detect a time column.")

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Pipeline")
    parser.add_argument("lab_data", help="Path to laboratory data file (.xlsx)")
    parser.add_argument("rt_data", help="Path to real-time data file (.xlsx)")
    parser.add_argument("-o", "--output", default="results.xlsx", help="Output file path (.xlsx)")

    args = parser.parse_args()

    print("Loading data...")
    lab_df = pd.read_excel(args.lab_data)
    rt_df = pd.read_excel(args.rt_data)

    # Find time columns
    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)
    print(f"Detected time columns: Lab -> {lab_time_col}, Real-time -> {rt_time_col}")

    # Parse times and clean
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Drop rows with missing time (NaT)
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort dataframes by time for merge_asof
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    print("Aligning data using merge_asof (backward direction)...")

    # Keep track of rt columns to check for NaNs after merging
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]

    # Align data (Laboratory data is left base, matched with past closest real-time data)
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Update columns to check in case of suffix appending
    final_rt_cols = []
    for col in rt_cols_to_check:
        if col in merged_df.columns:
            final_rt_cols.append(col)
        elif col + '_rt' in merged_df.columns:
            final_rt_cols.append(col + '_rt')

    # Drop rows where real-time features couldn't be matched (all nans in rt features)
    if len(final_rt_cols) > 0:
        merged_df = merged_df.dropna(subset=final_rt_cols, how='all')

    # Forward/backward fill the rest to handle missing values
    merged_df = merged_df.ffill().bfill()

    print(f"Data aligned. Shape: {merged_df.shape}")

    # ---------------------------------------------------------
    # 2. Time-series splitting (70% train, 15% val, 15% test)
    # ---------------------------------------------------------
    print("Splitting data...")
    n_samples = len(merged_df)
    train_end = int(0.7 * n_samples)
    val_end = int(0.85 * n_samples)

    train_df = merged_df.iloc[:train_end].copy()
    val_df = merged_df.iloc[train_end:val_end].copy()
    test_df = merged_df.iloc[val_end:].copy()
    print(f"Split shapes: Train {train_df.shape}, Val {val_df.shape}, Test {test_df.shape}")

    # Identify target column (assume it's the only non-time column in lab data)
    lab_cols = [c for c in lab_df.columns if c != lab_time_col]
    if len(lab_cols) == 0:
        raise ValueError("No target variable found in lab data.")
    target_col = lab_cols[0]
    print(f"Detected target column: {target_col}")

    # ---------------------------------------------------------
    # 3. Feature selection (Pearson correlation on train set)
    # ---------------------------------------------------------
    print("Performing feature selection on training set...")
    # Get numeric columns only, exclude time
    numeric_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
    if target_col in numeric_cols:
        numeric_cols.remove(target_col)

    selected_features = []
    for col in numeric_cols:
        corr = train_df[col].corr(train_df[target_col])
        if pd.notna(corr) and abs(corr) > 0.1:
            selected_features.append(col)

    print(f"Selected {len(selected_features)} features out of {len(numeric_cols)} based on correlation > 0.1.")
    if len(selected_features) == 0:
        print("Warning: No features passed correlation threshold. Using all numeric features.")
        selected_features = numeric_cols

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    # ---------------------------------------------------------
    # 4. Hyperparameter optimization and Training (SVR, PLS)
    # ---------------------------------------------------------
    print("Training SVR and PLS models with Hyperparameter Optimization...")

    # Create PredefinedSplit for train/val data
    # Combine train and val sets for GridSearchCV
    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))

    # Test fold: -1 for train, 0 for validation
    test_fold = np.concatenate([-1 * np.ones(len(X_train)), np.zeros(len(X_val))])
    ps = PredefinedSplit(test_fold)

    # Fallback CV if PredefinedSplit somehow fails (e.g., extremely small dataset)
    cv_strategy = ps if len(X_val) > 0 else 3

    # -- SVR --
    print("Optimizing SVR...")
    svr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])

    svr_param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto', 0.1, 0.01]
    }

    svr_grid = GridSearchCV(svr_pipeline, svr_param_grid, cv=cv_strategy, scoring='neg_mean_squared_error', n_jobs=-1)
    svr_grid.fit(X_train_val, y_train_val)
    best_svr = svr_grid.best_estimator_
    print(f"Best SVR Params: {svr_grid.best_params_}")

    # -- PLS --
    print("Optimizing PLS...")
    pls_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])

    max_components = min(len(selected_features), len(X_train))
    n_components_range = list(range(1, min(max_components + 1, 10))) # Test up to 9 components or max possible

    pls_param_grid = {
        'pls__n_components': n_components_range
    }

    pls_grid = GridSearchCV(pls_pipeline, pls_param_grid, cv=cv_strategy, scoring='neg_mean_squared_error', n_jobs=-1)
    pls_grid.fit(X_train_val, y_train_val)
    best_pls = pls_grid.best_estimator_
    print(f"Best PLS Params: {pls_grid.best_params_}")

    # Initialize results DataFrame for predictions
    results_df = test_df[[lab_time_col, target_col]].copy()
    results_df.rename(columns={target_col: 'True_Value'}, inplace=True)

    # Evaluate SVR
    svr_preds = best_svr.predict(X_test)
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5
    results_df['SVR_Prediction'] = svr_preds
    print(f"SVR Test RMSE: {svr_rmse:.4f}")

    # Evaluate PLS
    pls_preds = best_pls.predict(X_test)
    # PLS predict returns 2D array, flatten it to prevent ValueError
    pls_preds = pls_preds.flatten()
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5
    results_df['PLS_Prediction'] = pls_preds
    print(f"PLS Test RMSE: {pls_rmse:.4f}")

    # ---------------------------------------------------------
    # 5. LSTM Hyperparameter optimization and Training
    # ---------------------------------------------------------
    print("Optimizing PyTorch LSTM...")
    # Scale data for LSTM
    lstm_scaler = StandardScaler()
    X_train_scaled = lstm_scaler.fit_transform(X_train)
    X_val_scaled = lstm_scaler.transform(X_val)
    X_test_scaled = lstm_scaler.transform(X_test)

    # Grid search parameters
    seq_lengths = [3, 5, 10]
    hidden_sizes = [16, 32]
    learning_rates = [0.01, 0.001]

    best_lstm_model = None
    best_lstm_loss = float('inf')
    best_lstm_params = {}
    best_seq_len = 3

    for seq_len in seq_lengths:
        if seq_len > len(X_train_scaled) or seq_len > len(X_val_scaled):
            continue

        X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train, seq_len)
        X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val, seq_len)

        for hs in hidden_sizes:
            for lr in learning_rates:
                model, val_loss = train_lstm(X_train_seq, y_train_seq, X_val_seq, y_val_seq, hs, lr)
                if val_loss < best_lstm_loss:
                    best_lstm_loss = val_loss
                    best_lstm_model = model
                    best_lstm_params = {'seq_length': seq_len, 'hidden_size': hs, 'lr': lr}
                    best_seq_len = seq_len

    print(f"Best LSTM Params: {best_lstm_params}")

    # Evaluate LSTM
    if len(X_test_scaled) >= best_seq_len:
        X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test, best_seq_len)
        best_lstm_model.eval()
        with torch.no_grad():
            X_test_t = torch.tensor(X_test_seq, dtype=torch.float32)
            lstm_preds_seq = best_lstm_model(X_test_t).numpy().flatten()

        lstm_rmse = mean_squared_error(y_test_seq, lstm_preds_seq) ** 0.5
        print(f"LSTM Test RMSE: {lstm_rmse:.4f}")

        # Pad predictions to match the original test set length
        pad = np.full(best_seq_len - 1, np.nan)
        lstm_preds_full = np.concatenate((pad, lstm_preds_seq))
        results_df['LSTM_Prediction'] = lstm_preds_full
    else:
        print("Warning: Test set too small for best sequence length. Skipping LSTM evaluation.")
        results_df['LSTM_Prediction'] = np.nan

    # ---------------------------------------------------------
    # 6. Output to Excel
    # ---------------------------------------------------------
    print(f"Saving results to {args.output} ...")
    results_df.to_excel(args.output, index=False)
    print("Pipeline completed successfully.")

if __name__ == "__main__":
    main()
