import argparse
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import copy

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def create_sliding_windows(X, y, seq_length):
    xs = []
    ys = []
    for i in range(len(X) - seq_length + 1):
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length - 1])
    return np.array(xs), np.array(ys)

def detect_time_column(df):
    common_headers = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in common_headers:
            return col

    # Try parsing first 10 rows
    for col in df.select_dtypes(exclude=['number']).columns:
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except:
            continue

    raise ValueError("Could not automatically detect time column.")

def split_and_select_features(df, target_col, time_col):
    # Sequential split: 70% train, 15% val, 15% test
    n_total = len(df)
    train_end = int(n_total * 0.7)
    val_end = int(n_total * 0.85)

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    # Feature selection on training set
    numeric_train = train_df.select_dtypes(include=[np.number])
    if target_col not in numeric_train.columns:
        raise ValueError(f"Target column '{target_col}' must be numeric.")

    correlations = numeric_train.corrwith(numeric_train[target_col])
    # Select features with absolute correlation > 0.1, excluding target and time
    selected_features = correlations[abs(correlations) > 0.1].index.tolist()
    if target_col in selected_features:
        selected_features.remove(target_col)
    if time_col in selected_features:
        selected_features.remove(time_col)

    print(f"Selected {len(selected_features)} features based on Pearson correlation > 0.1")

    return train_df, val_df, test_df, selected_features

def align_data(lab_df, rt_df):
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    # Convert to datetime, drop NaT, sort
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(by=lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(by=rt_time_col)

    rt_cols_to_check = rt_df.columns.tolist()

    # Align data using merge_asof backward
    aligned_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Correctly resolve post-merge column names to drop missing
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]
    # Remove the rt_time_col from dropna subset if it was renamed, though right_on column is dropped by merge_asof or kept?
    # pandas.merge_asof keeps the left_on column, and if right_on has the same name it merges, otherwise keeps both.
    rt_cols_in_merged = [c for c in rt_cols_in_merged if c in aligned_df.columns and c != rt_time_col]

    if rt_cols_in_merged:
        aligned_df = aligned_df.dropna(subset=rt_cols_in_merged, how='all')

    return aligned_df, lab_time_col

def main():
    parser = argparse.ArgumentParser(description="Soft Sensor Pipeline")
    parser.add_argument("lab_data_file", help="Path to laboratory data Excel file")
    parser.add_argument("rt_data_file", help="Path to real-time data Excel file")
    parser.add_argument("-o", "--output_file", required=True, help="Path to output Excel file")

    args = parser.parse_args()

    print("Loading data...")
    lab_df = pd.read_excel(args.lab_data_file)
    rt_df = pd.read_excel(args.rt_data_file)

    print("Aligning data...")
    aligned_df, target_time_col = align_data(lab_df, rt_df)
    print(f"Data aligned. Shape: {aligned_df.shape}")

    # Assume target column is the first non-time numeric column from lab_df
    numeric_lab_cols = lab_df.select_dtypes(include=[np.number]).columns.tolist()
    if target_time_col in numeric_lab_cols:
        numeric_lab_cols.remove(target_time_col)

    if not numeric_lab_cols:
        raise ValueError("Could not find a numeric target variable in laboratory data.")

    target_col = numeric_lab_cols[0]
    print(f"Using target variable: {target_col}")

    print("Splitting data and selecting features...")
    train_df, val_df, test_df, selected_features = split_and_select_features(
        aligned_df, target_col, target_time_col
    )

    print(f"Train size: {len(train_df)}, Val size: {len(val_df)}, Test size: {len(test_df)}")

    # Prepare data for SVR and PLS
    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    # Combine train and val for GridSearchCV with PredefinedSplit
    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))

    # -1 for train, 0 for val
    test_fold = np.concatenate([-1 * np.ones(len(X_train)), np.zeros(len(X_val))])
    ps = PredefinedSplit(test_fold)

    # To handle cases where val set might be empty in tests
    cv_strategy = ps if len(X_val) > 0 else 3

    print("Training SVR...")
    svr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto', 0.1, 0.01],
        'svr__kernel': ['rbf']
    }
    svr_grid = GridSearchCV(svr_pipeline, svr_param_grid, cv=cv_strategy, scoring='neg_mean_squared_error', n_jobs=-1)
    svr_grid.fit(X_train_val, y_train_val)
    svr_best = svr_grid.best_estimator_
    print(f"SVR best params: {svr_grid.best_params_}")

    print("Training PLS...")
    max_components = min(len(selected_features), len(X_train))
    pls_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    pls_param_grid = {
        'pls__n_components': list(range(1, max_components + 1)) if max_components > 0 else [1]
    }
    pls_grid = GridSearchCV(pls_pipeline, pls_param_grid, cv=cv_strategy, scoring='neg_mean_squared_error', n_jobs=-1)
    pls_grid.fit(X_train_val, y_train_val)
    pls_best = pls_grid.best_estimator_
    print(f"PLS best params: {pls_grid.best_params_}")

    print("Training PyTorch LSTM...")
    # Standardize data for LSTM
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train_scaled = scaler_X.fit_transform(X_train)
    X_val_scaled = scaler_X.transform(X_val)
    X_test_scaled = scaler_X.transform(X_test)

    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
    y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1)).flatten()
    # Don't fit test y

    # LSTM Hyperparameters for simple grid search
    seq_lengths = [3, 5]
    hidden_sizes = [16, 32]
    learning_rates = [0.01, 0.001]
    num_epochs = 50
    patience = 5

    best_val_loss = float('inf')
    best_lstm_model = None
    best_lstm_params = {}

    input_size = len(selected_features)

    for seq_len in seq_lengths:
        if len(X_train_scaled) <= seq_len or len(X_val_scaled) <= seq_len:
            continue

        X_train_seq, y_train_seq = create_sliding_windows(X_train_scaled, y_train_scaled, seq_len)
        X_val_seq, y_val_seq = create_sliding_windows(X_val_scaled, y_val_scaled, seq_len)

        train_dataset = TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32), torch.tensor(y_train_seq, dtype=torch.float32))
        val_dataset = TensorDataset(torch.tensor(X_val_seq, dtype=torch.float32), torch.tensor(y_val_seq, dtype=torch.float32))

        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

        for hidden_size in hidden_sizes:
            for lr in learning_rates:
                model = LSTMModel(input_size, hidden_size)
                criterion = nn.MSELoss()
                optimizer = torch.optim.Adam(model.parameters(), lr=lr)

                # Early stopping tracking
                epochs_no_improve = 0
                min_val_loss_curr = float('inf')
                best_model_state_curr = None

                for epoch in range(num_epochs):
                    model.train()
                    for batch_X, batch_y in train_loader:
                        optimizer.zero_grad()
                        outputs = model(batch_X)
                        loss = criterion(outputs.view(-1), batch_y.view(-1))
                        loss.backward()
                        optimizer.step()

                    model.eval()
                    val_loss = 0.0
                    with torch.no_grad():
                        for batch_X, batch_y in val_loader:
                            outputs = model(batch_X)
                            loss = criterion(outputs.view(-1), batch_y.view(-1))
                            val_loss += loss.item() * batch_X.size(0)
                    val_loss /= len(val_dataset)

                    if val_loss < min_val_loss_curr:
                        min_val_loss_curr = val_loss
                        best_model_state_curr = copy.deepcopy(model.state_dict())
                        epochs_no_improve = 0
                    else:
                        epochs_no_improve += 1

                    if epochs_no_improve >= patience:
                        break

                if min_val_loss_curr < best_val_loss:
                    best_val_loss = min_val_loss_curr
                    model.load_state_dict(best_model_state_curr)
                    best_lstm_model = model
                    best_lstm_params = {'seq_length': seq_len, 'hidden_size': hidden_size, 'lr': lr}

    print(f"LSTM best params: {best_lstm_params}")

    print("Evaluating models on Test Set...")
    # SVR
    svr_preds = svr_best.predict(X_test)
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5

    # PLS
    pls_preds = pls_best.predict(X_test).flatten()
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    # LSTM
    seq_len = best_lstm_params.get('seq_length', 3)
    lstm_rmse = np.nan
    lstm_preds_full = np.full(len(y_test), np.nan)

    if best_lstm_model is not None and len(X_test_scaled) > seq_len:
        X_test_seq, y_test_seq = create_sliding_windows(X_test_scaled, y_test, seq_len)
        best_lstm_model.eval()
        with torch.no_grad():
            outputs = best_lstm_model(torch.tensor(X_test_seq, dtype=torch.float32))
            # Inverse transform predictions
            lstm_preds_scaled = outputs.numpy().reshape(-1, 1)
            lstm_preds = scaler_y.inverse_transform(lstm_preds_scaled).flatten()
            lstm_rmse = mean_squared_error(y_test_seq, lstm_preds) ** 0.5

            # Pad with NaNs for the initial sequence length missing predictions
            lstm_preds_full[(seq_len - 1):] = lstm_preds

    print(f"Test RMSE - SVR: {svr_rmse:.4f}, PLS: {pls_rmse:.4f}, LSTM: {lstm_rmse:.4f}")

    print("Saving results...")
    test_timestamps = test_df[target_time_col].values

    results_df = pd.DataFrame({
        'Timestamp': test_timestamps,
        'True Target': y_test,
        'SVR_Pred': svr_preds,
        'PLS_Pred': pls_preds,
        'LSTM_Pred': lstm_preds_full
    })

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output_file) as writer:
        results_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Results saved to {args.output_file}")

if __name__ == "__main__":
    main()
