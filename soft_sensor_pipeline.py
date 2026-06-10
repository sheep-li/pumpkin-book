import argparse
import pandas as pd
import numpy as np
import copy
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

def find_time_column(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Try by name heuristic
    for col in df.columns:
        col_lower = str(col).lower()
        if any(kw in col_lower for kw in ['time', 'date', 'timestamp', '时间', '日期']):
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except:
                pass

    # Fallback try parsing first 10 rows
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            try:
                pd.to_datetime(df[col].head(10))
                df[col] = pd.to_datetime(df[col])
                return col
            except:
                pass
    return None

def align_data(lab_df, rt_df):
    lab_time = find_time_column(lab_df)
    rt_time = find_time_column(rt_df)

    if not lab_time or not rt_time:
        raise ValueError("Could not find time columns in both files")

    lab_df = lab_df.dropna(subset=[lab_time]).sort_values(lab_time)
    rt_df = rt_df.dropna(subset=[rt_time]).sort_values(rt_time)

    # Fill NAs
    lab_df = lab_df.ffill().bfill()
    rt_df = rt_df.ffill().bfill()

    merged = pd.merge_asof(
        lab_df, rt_df,
        left_on=lab_time, right_on=rt_time,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Drop rows where real-time matching failed
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time]
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time else c for c in rt_cols_to_check]
    merged = merged.dropna(subset=rt_cols_in_merged, how='all')

    return merged, lab_time

def split_data(df):
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train = df.iloc[:train_end]
    val = df.iloc[train_end:val_end]
    test = df.iloc[val_end:]
    return train, val, test

def select_features(train_df, target_col):
    numeric_df = train_df.select_dtypes(include=[np.number])
    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column {target_col} is not numeric.")

    correlations = numeric_df.corr()[target_col].drop(target_col)
    selected = correlations[correlations.abs() > 0.1].index.tolist()
    return selected

def create_predefined_split(X_train, X_val):
    test_fold = np.concatenate([
        np.full(len(X_train), -1),
        np.full(len(X_val), 0)
    ])
    return PredefinedSplit(test_fold)

# ML Models
def train_svr(X_train, y_train, X_val, y_val):
    X_combined = pd.concat([X_train, X_val])
    y_combined = pd.concat([y_train, y_val])
    ps = create_predefined_split(X_train, X_val)

    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])

    param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto', 0.1, 0.01]
    }

    # fallback cv if validation set is too small/empty
    cv = ps if len(X_val) > 0 else 3

    grid = GridSearchCV(pipe, param_grid, cv=cv, scoring='neg_mean_squared_error', n_jobs=-1)
    grid.fit(X_combined, y_combined)
    return grid.best_estimator_

def train_pls(X_train, y_train, X_val, y_val):
    X_combined = pd.concat([X_train, X_val])
    y_combined = pd.concat([y_train, y_val])
    ps = create_predefined_split(X_train, X_val)

    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])

    max_comp = min(X_combined.shape[1], X_combined.shape[0])
    # Try a few components
    comps = [c for c in [1, 2, 3, 5, 10] if c <= max_comp]
    if not comps:
        comps = [max_comp] if max_comp > 0 else [1]

    param_grid = {
        'pls__n_components': comps
    }

    cv = ps if len(X_val) > 0 else 3
    grid = GridSearchCV(pipe, param_grid, cv=cv, scoring='neg_mean_squared_error', n_jobs=-1)
    grid.fit(X_combined, y_combined)
    return grid.best_estimator_

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.linear = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.linear(out[:, -1, :])
        return out

def create_sequences(X, y, seq_length):
    xs = []
    ys = []
    X_arr = X.values if isinstance(X, pd.DataFrame) else X
    y_arr = y.values if isinstance(y, pd.Series) else y
    for i in range(len(X_arr) - seq_length + 1):
        xs.append(X_arr[i:(i + seq_length)])
        ys.append(y_arr[i + seq_length - 1])
    return np.array(xs), np.array(ys)

def train_lstm(X_train, y_train, X_val, y_val, seq_length=3):
    scaler_x = StandardScaler()
    scaler_y = StandardScaler()

    X_train_scaled = scaler_x.fit_transform(X_train)
    y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).flatten()
    X_val_scaled = scaler_x.transform(X_val)
    y_val_scaled = scaler_y.transform(y_val.values.reshape(-1, 1)).flatten()

    if len(X_train_scaled) < seq_length or len(X_val_scaled) < seq_length:
        print("Warning: data too short for sequences, reducing seq_length")
        seq_length = min(len(X_train_scaled), len(X_val_scaled))
        if seq_length < 1:
            seq_length = 1

    # Create sequences
    X_seq_tr, y_seq_tr = create_sequences(X_train_scaled, y_train_scaled, seq_length)
    X_seq_v, y_seq_v = create_sequences(X_val_scaled, y_val_scaled, seq_length)

    if len(X_seq_tr) == 0 or len(X_seq_v) == 0:
        raise ValueError("Not enough data to create sequences")

    # Simple grid search loop
    hidden_sizes = [16, 32]
    lrs = [0.01, 0.001]

    best_loss = float('inf')
    best_model_state = None
    best_params = {}

    input_size = X_train_scaled.shape[1]

    train_dataset = TensorDataset(torch.FloatTensor(X_seq_tr), torch.FloatTensor(y_seq_tr))
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    criterion = nn.MSELoss()

    # Hyperparameter tuning
    for hs in hidden_sizes:
        for lr in lrs:
            model = LSTMModel(input_size, hs)
            optimizer = optim.Adam(model.parameters(), lr=lr)

            # Train for a few epochs
            for epoch in range(50):
                model.train()
                for batch_x, batch_y in train_loader:
                    optimizer.zero_grad()
                    out = model(batch_x)
                    loss = criterion(out.view(-1), batch_y.view(-1))
                    loss.backward()
                    optimizer.step()

            # Validate
            model.eval()
            with torch.no_grad():
                val_out = model(torch.FloatTensor(X_seq_v))
                val_loss = criterion(val_out.view(-1), torch.FloatTensor(y_seq_v).view(-1)).item()

            if val_loss < best_loss:
                best_loss = val_loss
                best_model_state = copy.deepcopy(model.state_dict())
                best_params = {'hs': hs, 'lr': lr}

    # Final model
    final_model = LSTMModel(input_size, best_params['hs'])
    final_model.load_state_dict(best_model_state)

    def predict(X_test):
        X_test_scaled = scaler_x.transform(X_test)
        if len(X_test_scaled) < seq_length:
            return np.full(len(X_test_scaled), np.nan)

        # For predicting over the whole test set, we create sequences.
        # But predictions correspond to i + seq_length - 1
        X_seq_t, _ = create_sequences(X_test_scaled, np.zeros(len(X_test_scaled)), seq_length)
        final_model.eval()
        with torch.no_grad():
            preds_scaled = final_model(torch.FloatTensor(X_seq_t)).numpy()

        preds = scaler_y.inverse_transform(preds_scaled).flatten()

        # Pad beginning with NaNs
        padded_preds = np.full(len(X_test), np.nan)
        padded_preds[seq_length - 1:] = preds
        return padded_preds

    return predict

def main():
    parser = argparse.ArgumentParser(description="Soft Sensor Pipeline")
    parser.add_argument('lab_data', help="Laboratory data file (xlsx)")
    parser.add_argument('rt_data', help="Real-time data file (xlsx)")
    parser.add_argument('-o', '--output', default='output.xlsx', help="Output file name")
    args = parser.parse_args()

    print(f"Loading data from {args.lab_data} and {args.rt_data}...")
    lab_df = pd.read_excel(args.lab_data)
    rt_df = pd.read_excel(args.rt_data)

    print("Aligning data...")
    merged_df, time_col = align_data(lab_df, rt_df)

    # Assuming first non-time column from lab_data is the target
    lab_time = find_time_column(lab_df)
    lab_cols = [c for c in lab_df.columns if c != lab_time]
    target_col = lab_cols[0]

    print(f"Target column: {target_col}")

    print("Splitting data...")
    train_df, val_df, test_df = split_data(merged_df)

    print("Selecting features...")
    features = select_features(train_df, target_col)
    # Exclude target and time
    features = [f for f in features if f != target_col and f != time_col]
    if not features:
        print("No features correlated > 0.1. Using all numeric features.")
        numeric_cols = train_df.select_dtypes(include=[np.number]).columns
        features = [f for f in numeric_cols if f != target_col and f != time_col]

    print(f"Selected {len(features)} features.")

    X_train = train_df[features]
    y_train = train_df[target_col]
    X_val = val_df[features]
    y_val = val_df[target_col]
    X_test = test_df[features]
    y_test = test_df[target_col]

    print("Training SVR...")
    svr_model = train_svr(X_train, y_train, X_val, y_val)
    svr_preds = svr_model.predict(X_test)

    print("Training PLS...")
    pls_model = train_pls(X_train, y_train, X_val, y_val)
    pls_preds = pls_model.predict(X_test).flatten()

    print("Training LSTM...")
    lstm_predict = train_lstm(X_train, y_train, X_val, y_val, seq_length=3)
    lstm_preds = lstm_predict(X_test)

    print("Calculating Metrics...")
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    # For LSTM, calculate RMSE only on non-NaN entries
    valid_lstm_idx = ~np.isnan(lstm_preds)
    if valid_lstm_idx.sum() > 0:
        lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        lstm_rmse = np.nan

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    print(metrics_df)

    preds_df = pd.DataFrame({
        'Time': test_df[time_col],
        'True_Value': y_test,
        'SVR_Pred': svr_preds,
        'PLS_Pred': pls_preds,
        'LSTM_Pred': lstm_preds
    })

    print(f"Saving to {args.output}...")
    with pd.ExcelWriter(args.output) as writer:
        preds_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print("Done.")

if __name__ == '__main__':
    main()
