import argparse
import pandas as pd
import numpy as np
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV, PredefinedSplit, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression

def detect_time_column(df):
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # Fallback: check first 10 rows
    non_numeric_cols = df.select_dtypes(exclude=[np.number]).columns
    for col in non_numeric_cols:
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except:
            pass
    raise ValueError("Could not automatically detect time column")

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def create_sliding_windows(data, target, seq_length):
    x = []
    y = []
    for i in range(len(data) - seq_length + 1):
        x.append(data[i:(i + seq_length)])
        y.append(target[i + seq_length - 1])
    return np.array(x), np.array(y)

def train_lstm(X_train, y_train, X_val, y_val, seq_length, hidden_size, lr, epochs=100):
    X_train_seq, y_train_seq = create_sliding_windows(X_train, y_train, seq_length)
    X_val_seq, y_val_seq = create_sliding_windows(X_val, y_val, seq_length)

    if len(X_train_seq) == 0 or len(X_val_seq) == 0:
        return None, float('inf')

    X_train_t = torch.tensor(X_train_seq, dtype=torch.float32)
    y_train_t = torch.tensor(y_train_seq, dtype=torch.float32)
    X_val_t = torch.tensor(X_val_seq, dtype=torch.float32)
    y_val_t = torch.tensor(y_val_seq, dtype=torch.float32)

    model = LSTMModel(input_size=X_train.shape[1], hidden_size=hidden_size)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_loss = float('inf')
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
            val_outputs = model(X_val_t)
            val_loss = criterion(val_outputs.view(-1), y_val_t.view(-1)).item()

        if val_loss < best_loss:
            best_loss = val_loss
            best_model = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            break

    model.load_state_dict(best_model)
    return model, best_loss

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Pipeline")
    parser.add_argument("lab_data_file", help="Path to laboratory data Excel file")
    parser.add_argument("rt_data_file", help="Path to real-time data Excel file")
    parser.add_argument("-o", "--output_file", required=True, help="Path to output Excel file")
    args = parser.parse_args()

    # Load data
    lab_df = pd.read_excel(args.lab_data_file)
    rt_df = pd.read_excel(args.rt_data_file)

    # Detect time columns
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    # Ensure datetime and sort
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.sort_values(by=lab_time_col).reset_index(drop=True)
    rt_df = rt_df.sort_values(by=rt_time_col).reset_index(drop=True)

    # Align data
    merged_df = pd.merge_asof(
        lab_df, rt_df,
        left_on=lab_time_col, right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Assume lab data has target, other columns are features.
    # To keep it general, the target is the first numeric column from lab_df after time, or we just use the last column as target.
    # Let's assume the last column of lab_df is the target if not specified.
    # A better approach: any numeric column in lab_df except time can be target. Let's use the first numeric column of lab_df as target.
    lab_numeric_cols = lab_df.select_dtypes(include=[np.number]).columns
    if len(lab_numeric_cols) == 0:
        raise ValueError("No numeric target column found in lab data")
    target_col = lab_numeric_cols[0]

    # Handle missing values
    merged_df = merged_df.ffill().bfill()

    # Split data sequentially
    n = len(merged_df)
    train_end = int(0.7 * n)
    val_end = int(0.85 * n)

    train_df = merged_df.iloc[:train_end]
    val_df = merged_df.iloc[train_end:val_end]
    test_df = merged_df.iloc[val_end:]

    # Feature selection on training set
    train_numeric = train_df.select_dtypes(include=[np.number])
    correlations = train_numeric.corr()[target_col]
    selected_features = correlations[correlations.abs() > 0.1].index.tolist()
    if target_col in selected_features:
        selected_features.remove(target_col)

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    # Standardize data for neural network
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # Prepare PredefinedSplit for SVR and PLS
    X_cv = np.vstack((X_train, X_val))
    y_cv = np.concatenate((y_train, y_val))
    test_fold = np.concatenate((np.full(len(X_train), -1), np.full(len(X_val), 0)))
    ps = PredefinedSplit(test_fold)

    cv_strategy = ps if len(X_val) > 0 else KFold(n_splits=3)

    # Train SVR
    svr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto', 0.1, 1],
        'svr__kernel': ['rbf', 'linear']
    }
    svr_grid = GridSearchCV(svr_pipeline, svr_param_grid, cv=cv_strategy, scoring='neg_mean_squared_error')
    svr_grid.fit(X_cv, y_cv)
    svr_preds = svr_grid.predict(X_test)
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5

    # Train PLS
    pls_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    max_components = min(X_cv.shape[1], X_cv.shape[0])
    pls_param_grid = {
        'pls__n_components': range(1, min(10, max_components + 1))
    }
    pls_grid = GridSearchCV(pls_pipeline, pls_param_grid, cv=cv_strategy, scoring='neg_mean_squared_error')
    pls_grid.fit(X_cv, y_cv)
    pls_preds = pls_grid.predict(X_test).flatten()
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    # Train LSTM
    best_lstm_model = None
    best_lstm_loss = float('inf')
    best_seq_len = 1

    seq_lengths = [1, 3, 5]
    hidden_sizes = [16, 32, 64]
    lrs = [0.01, 0.001]

    for seq_len in seq_lengths:
        if len(X_train_scaled) <= seq_len or len(X_val_scaled) <= seq_len:
            continue
        for hidden_size in hidden_sizes:
            for lr in lrs:
                model, loss = train_lstm(X_train_scaled, y_train, X_val_scaled, y_val, seq_len, hidden_size, lr)
                if loss < best_lstm_loss:
                    best_lstm_loss = loss
                    best_lstm_model = model
                    best_seq_len = seq_len

    if best_lstm_model is not None:
        X_test_seq, _ = create_sliding_windows(X_test_scaled, y_test, best_seq_len)
        if len(X_test_seq) > 0:
            X_test_t = torch.tensor(X_test_seq, dtype=torch.float32)
            best_lstm_model.eval()
            with torch.no_grad():
                lstm_preds_seq = best_lstm_model(X_test_t).view(-1).numpy()
            lstm_preds = np.full(len(y_test), np.nan)
            lstm_preds[best_seq_len - 1:] = lstm_preds_seq

            valid_lstm_idx = ~np.isnan(lstm_preds)
            if valid_lstm_idx.sum() > 0:
                lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
            else:
                lstm_rmse = np.nan
        else:
            lstm_preds = np.full(len(y_test), np.nan)
            lstm_rmse = np.nan
    else:
        lstm_preds = np.full(len(y_test), np.nan)
        lstm_rmse = np.nan

    # Prepare output
    results_df = test_df.copy()
    results_df['SVR_Predictions'] = svr_preds
    results_df['PLS_Predictions'] = pls_preds
    results_df['LSTM_Predictions'] = lstm_preds

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output_file) as writer:
        results_df.to_excel(writer, sheet_name='Test_Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print("Pipeline completed successfully. Results saved to", args.output_file)

if __name__ == "__main__":
    main()
