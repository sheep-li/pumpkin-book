import argparse
import pandas as pd
import numpy as np
import copy
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
import torch.optim as optim

def find_time_column(df):
    time_keywords = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in time_keywords:
            return col

    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except Exception:
            pass
    raise ValueError("Cannot automatically detect time column")

def align_data(lab_df, rt_df):
    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    merged_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='backward', suffixes=('', '_rt'))

    # Identify overlapping columns that got the '_rt' suffix
    rt_cols_to_check = [col for col in merged_df.columns if col.endswith('_rt')]
    if not rt_cols_to_check:
        # If no overlaps, check the original rt_df columns in merged_df (except the time column)
        rt_cols_to_check = [col for col in rt_df.columns if col != rt_time_col and col in merged_df.columns]

    merged_df = merged_df.dropna(subset=rt_cols_to_check, how='all').reset_index(drop=True)
    return merged_df, lab_time_col

def create_sliding_windows(data, targets, seq_length):
    xs = []
    ys = []
    for i in range(len(data) - seq_length + 1):
        x = data[i:(i + seq_length)]
        y = targets[i + seq_length - 1]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def train_lstm(X_train, y_train, X_val, y_val, seq_length, hidden_size, lr, epochs=100, patience=10):
    X_train_seq, y_train_seq = create_sliding_windows(X_train, y_train, seq_length)
    X_val_seq, y_val_seq = create_sliding_windows(X_val, y_val, seq_length)

    if len(X_train_seq) == 0 or len(X_val_seq) == 0:
        return None, float('inf')

    scaler = StandardScaler()

    # Reshape for scaling
    X_train_flat = X_train_seq.reshape(-1, X_train_seq.shape[-1])
    X_val_flat = X_val_seq.reshape(-1, X_val_seq.shape[-1])

    X_train_scaled_flat = scaler.fit_transform(X_train_flat)
    X_val_scaled_flat = scaler.transform(X_val_flat)

    X_train_scaled = X_train_scaled_flat.reshape(X_train_seq.shape)
    X_val_scaled = X_val_scaled_flat.reshape(X_val_seq.shape)

    X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train_seq, dtype=torch.float32)
    X_val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val_seq, dtype=torch.float32)

    model = LSTMModel(input_size=X_train.shape[1], hidden_size=hidden_size)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_loss = float('inf')
    best_model = None
    epochs_no_improve = 0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train_tensor)
        loss = criterion(outputs.view(-1), y_train_tensor.view(-1))
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_tensor)
            val_loss = criterion(val_outputs.view(-1), y_val_tensor.view(-1))

            if val_loss < best_loss:
                best_loss = val_loss
                best_model = copy.deepcopy(model.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if epochs_no_improve >= patience:
                break

    model.load_state_dict(best_model)
    return model, scaler, best_loss

def predict_lstm(model, scaler, X_test, seq_length):
    if len(X_test) < seq_length:
        return np.full(len(X_test), np.nan)

    X_test_seq, _ = create_sliding_windows(X_test, np.zeros(len(X_test)), seq_length)

    X_test_flat = X_test_seq.reshape(-1, X_test_seq.shape[-1])
    X_test_scaled_flat = scaler.transform(X_test_flat)
    X_test_scaled = X_test_scaled_flat.reshape(X_test_seq.shape)

    X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)

    model.eval()
    with torch.no_grad():
        preds = model(X_test_tensor).view(-1).numpy()

    padded_preds = np.full(len(X_test), np.nan)
    padded_preds[seq_length - 1:] = preds
    return padded_preds

def main():
    parser = argparse.ArgumentParser(description="Soft Sensor Pipeline")
    parser.add_argument("lab_data", help="Path to lab data excel file")
    parser.add_argument("rt_data", help="Path to real-time data excel file")
    parser.add_argument("-o", "--output", required=True, help="Path to output excel file")
    args = parser.parse_args()

    lab_df = pd.read_excel(args.lab_data)
    rt_df = pd.read_excel(args.rt_data)

    merged_df, time_col = align_data(lab_df, rt_df)

    # Assume target is the first numeric column from lab_df not used as time
    lab_numeric_cols = lab_df.select_dtypes(include=[np.number]).columns
    target_col = lab_numeric_cols[0]

    # Split data sequentially
    n = len(merged_df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = merged_df.iloc[:train_end]
    val_df = merged_df.iloc[train_end:val_end]
    test_df = merged_df.iloc[val_end:]

    # Feature selection on training set
    numeric_cols = train_df.select_dtypes(include=[np.number]).columns
    feature_cols = [c for c in numeric_cols if c != target_col and c != time_col]

    selected_features = []
    for col in feature_cols:
        # Drop NaNs for correlation calculation
        valid_idx = train_df[col].notna() & train_df[target_col].notna()
        if valid_idx.sum() > 1:
            corr = train_df.loc[valid_idx, col].corr(train_df.loc[valid_idx, target_col])
            if pd.notna(corr) and abs(corr) > 0.1:
                selected_features.append(col)

    if not selected_features:
        print("No features selected. Using all numeric features.")
        selected_features = feature_cols

    X_train = train_df[selected_features].ffill().bfill().values
    y_train = train_df[target_col].ffill().bfill().values

    X_val = val_df[selected_features].ffill().bfill().values
    y_val = val_df[target_col].ffill().bfill().values

    X_test = test_df[selected_features].ffill().bfill().values
    y_test = test_df[target_col].values

    # Concatenate train and val for GridSearchCV
    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))

    test_fold = np.concatenate([-1 * np.ones(len(X_train)), np.zeros(len(X_val))])
    ps = PredefinedSplit(test_fold)

    # SVR
    svr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto']
    }
    svr_grid = GridSearchCV(svr_pipeline, svr_param_grid, cv=ps, scoring='neg_mean_squared_error')
    svr_grid.fit(X_train_val, y_train_val)
    svr_preds = svr_grid.predict(X_test)

    # PLS
    max_components = min(len(selected_features), len(X_train_val))
    pls_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    pls_param_grid = {
        'pls__n_components': range(1, max_components + 1)
    }
    pls_grid = GridSearchCV(pls_pipeline, pls_param_grid, cv=ps, scoring='neg_mean_squared_error')
    pls_grid.fit(X_train_val, y_train_val)
    pls_preds = pls_grid.predict(X_test).flatten()

    # LSTM Grid Search
    seq_lengths = [3, 5]
    hidden_sizes = [16, 32]
    lrs = [0.01, 0.001]

    best_lstm_loss = float('inf')
    best_lstm_model = None
    best_scaler = None
    best_seq_length = 3

    for seq in seq_lengths:
        for hs in hidden_sizes:
            for lr in lrs:
                model, scaler, val_loss = train_lstm(X_train, y_train, X_val, y_val, seq, hs, lr)
                if val_loss < best_lstm_loss:
                    best_lstm_loss = val_loss
                    best_lstm_model = model
                    best_scaler = scaler
                    best_seq_length = seq

    lstm_preds = predict_lstm(best_lstm_model, best_scaler, X_test, best_seq_length)

    # Evaluate Test Results
    test_results = pd.DataFrame({
        time_col: test_df[time_col].values,
        'True_Value': y_test,
        'SVR_Prediction': svr_preds,
        'PLS_Prediction': pls_preds,
        'LSTM_Prediction': lstm_preds
    })

    metrics = []

    # Calculate RMSE, dropping NaNs for true values
    valid_svr_pls = ~np.isnan(y_test)
    if valid_svr_pls.sum() > 0:
        svr_rmse = mean_squared_error(y_test[valid_svr_pls], svr_preds[valid_svr_pls]) ** 0.5
        pls_rmse = mean_squared_error(y_test[valid_svr_pls], pls_preds[valid_svr_pls]) ** 0.5
    else:
        svr_rmse = np.nan
        pls_rmse = np.nan

    metrics.append({'Model': 'SVR', 'RMSE': svr_rmse})
    metrics.append({'Model': 'PLS', 'RMSE': pls_rmse})

    valid_lstm = ~np.isnan(y_test) & ~np.isnan(lstm_preds)
    if valid_lstm.sum() > 0:
        lstm_rmse = mean_squared_error(y_test[valid_lstm], lstm_preds[valid_lstm]) ** 0.5
    else:
        lstm_rmse = np.nan

    metrics.append({'Model': 'LSTM', 'RMSE': lstm_rmse})

    metrics_df = pd.DataFrame(metrics)

    with pd.ExcelWriter(args.output) as writer:
        test_results.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)
        pd.DataFrame({'Selected_Features': selected_features}).to_excel(writer, sheet_name='Features', index=False)

    print(f"Results saved to {args.output}")

if __name__ == '__main__':
    main()
