import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import copy
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.metrics import mean_squared_error

def detect_time_column(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    time_keywords = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if any(keyword in str(col).lower() for keyword in time_keywords):
            return col

    # Try parsing first 10 rows
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            try:
                pd.to_datetime(df[col].head(10))
                return col
            except:
                pass
    return None

def align_data(lab_df, rt_df):
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    if not lab_time_col or not rt_time_col:
        raise ValueError("Could not automatically detect time columns.")

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Drop NaT
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    merged_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='backward', suffixes=('', '_rt'))

    # Drop rows that couldn't be matched with rt_df (all rt_df columns are NaN)
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]
    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    return merged_df, lab_time_col

def select_features(df, target_col, time_col, threshold=0.1):
    numeric_df = df.select_dtypes(include=[np.number])
    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column '{target_col}' must be numeric.")

    correlations = numeric_df.corr()[target_col].drop(target_col)
    selected_features = correlations[correlations.abs() > threshold].index.tolist()

    # Remove time columns from selected features if they got included
    selected_features = [f for f in selected_features if f != time_col and 'time' not in f.lower()]

    return selected_features

def split_data(df, time_col):
    df = df.sort_values(by=time_col).reset_index(drop=True)
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    # Fill missing values to avoid issues in modeling
    train_df = train_df.ffill().bfill()
    val_df = val_df.ffill().bfill()
    test_df = test_df.ffill().bfill()

    return train_df, val_df, test_df

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Soft Sensor ML Pipeline")
    parser.add_argument("lab_data", help="Path to laboratory data file (.xlsx)")
    parser.add_argument("rt_data", help="Path to real-time data file (.xlsx)")
    parser.add_argument("-o", "--output", default="output.xlsx", help="Output file path (.xlsx)")
    args = parser.parse_args()

    lab_df = pd.read_excel(args.lab_data)
    rt_df = pd.read_excel(args.rt_data)

    print("Aligning data...")
    merged_df, time_col = align_data(lab_df, rt_df)
    print(f"Data aligned. Shape: {merged_df.shape}")

    # Assume target is the first numeric column from lab_df (excluding time)
    lab_numeric_cols = lab_df.select_dtypes(include=[np.number]).columns
    target_col = [c for c in lab_numeric_cols if c != time_col][0]
    print(f"Target column identified as: {target_col}")

    print("Splitting data...")
    train_df, val_df, test_df = split_data(merged_df, time_col)
    print(f"Train: {train_df.shape}, Val: {val_df.shape}, Test: {test_df.shape}")

    print("Selecting features based on training data correlation...")
    features = select_features(train_df, target_col, time_col)
    print(f"Selected {len(features)} features: {features}")

    X_train = train_df[features].values
    y_train = train_df[target_col].values
    X_val = val_df[features].values
    y_val = val_df[target_col].values
    X_test = test_df[features].values
    y_test = test_df[target_col].values

    print("Training SVR model...")
    # Prepare predefined split for GridSearchCV using train and val sets
    split_index = [-1] * len(X_train) + [0] * len(X_val)
    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))

    ps = PredefinedSplit(test_fold=split_index)
    cv_strategy = ps if len(X_val) > 0 else 3 # fallback to 3-fold if val empty

    svr_pipe = Pipeline([('scaler', StandardScaler()), ('svr', SVR())])
    svr_params = {'svr__C': [0.1, 1, 10], 'svr__gamma': ['scale', 'auto', 0.1, 1], 'svr__kernel': ['rbf']}
    svr_grid = GridSearchCV(svr_pipe, svr_params, cv=cv_strategy, scoring='neg_mean_squared_error', n_jobs=-1)
    svr_grid.fit(X_train_val, y_train_val)
    best_svr = svr_grid.best_estimator_
    svr_preds = best_svr.predict(X_test)
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5
    print(f"SVR Test RMSE: {svr_rmse:.4f}")

    print("Training PLS model...")
    pls_pipe = Pipeline([('scaler', StandardScaler()), ('pls', PLSRegression())])
    n_features = X_train.shape[1]
    n_samples = X_train.shape[0]
    max_components = min(n_features, n_samples)
    pls_params = {'pls__n_components': range(1, min(10, max_components + 1))}
    pls_grid = GridSearchCV(pls_pipe, pls_params, cv=cv_strategy, scoring='neg_mean_squared_error', n_jobs=-1)
    pls_grid.fit(X_train_val, y_train_val)
    best_pls = pls_grid.best_estimator_
    pls_preds = best_pls.predict(X_test).flatten()
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5
    print(f"PLS Test RMSE: {pls_rmse:.4f}")

    print("Training LSTM model...")
    # Scale data for LSTM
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

    seq_length = 3
    X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train_scaled, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val_scaled, seq_length)
    X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test_scaled, seq_length)

    train_data = TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32), torch.tensor(y_train_seq, dtype=torch.float32))
    val_data = TensorDataset(torch.tensor(X_val_seq, dtype=torch.float32), torch.tensor(y_val_seq, dtype=torch.float32))
    test_data = TensorDataset(torch.tensor(X_test_seq, dtype=torch.float32), torch.tensor(y_test_seq, dtype=torch.float32))

    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=32, shuffle=False)

    class LSTMModel(nn.Module):
        def __init__(self, input_size, hidden_size, num_layers=1):
            super().__init__()
            self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
            self.fc = nn.Linear(hidden_size, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            out = self.fc(out[:, -1, :])
            return out.view(-1)

    input_size = X_train_seq.shape[2]
    criterion = nn.MSELoss()

    # LSTM Hyperparameter Optimization (Grid Search)
    lstm_param_grid = {
        'hidden_size': [32, 64],
        'lr': [0.001, 0.01]
    }

    best_overall_val_loss = float('inf')
    best_lstm_params = None
    best_lstm_weights = None
    best_lstm_model = None

    for hidden_size in lstm_param_grid['hidden_size']:
        for lr in lstm_param_grid['lr']:
            model = LSTMModel(input_size, hidden_size, num_layers=1)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)

            epochs = 100
            patience = 10
            best_loss = float('inf')
            best_model_weights = copy.deepcopy(model.state_dict())
            counter = 0

            for epoch in range(epochs):
                model.train()
                for batch_X, batch_y in train_loader:
                    optimizer.zero_grad()
                    outputs = model(batch_X)
                    loss = criterion(outputs, batch_y)
                    loss.backward()
                    optimizer.step()

                model.eval()
                val_loss = 0
                with torch.no_grad():
                    for batch_X, batch_y in val_loader:
                        outputs = model(batch_X)
                        val_loss += criterion(outputs, batch_y).item()
                val_loss /= len(val_loader) if len(val_loader) > 0 else 1

                if val_loss < best_loss:
                    best_loss = val_loss
                    best_model_weights = copy.deepcopy(model.state_dict())
                    counter = 0
                else:
                    counter += 1
                    if counter >= patience:
                        break

            if best_loss < best_overall_val_loss:
                best_overall_val_loss = best_loss
                best_lstm_params = {'hidden_size': hidden_size, 'lr': lr}
                best_lstm_weights = copy.deepcopy(best_model_weights)
                best_lstm_model = LSTMModel(input_size, hidden_size, num_layers=1)

    print(f"Best LSTM Params: {best_lstm_params}")
    best_lstm_model.load_state_dict(best_lstm_weights)
    best_lstm_model.eval()

    lstm_preds_scaled = []
    with torch.no_grad():
        for batch_X, _ in test_loader:
            outputs = best_lstm_model(batch_X)
            lstm_preds_scaled.extend(outputs.numpy())

    lstm_preds_scaled = np.array(lstm_preds_scaled)
    lstm_preds = scaler_y.inverse_transform(lstm_preds_scaled.reshape(-1, 1)).flatten()

    # Pad lstm predictions to match the length of the test set
    pad_len = len(y_test) - len(lstm_preds)
    lstm_preds_padded = np.pad(lstm_preds, (pad_len, 0), constant_values=np.nan)

    valid_lstm_idx = ~np.isnan(lstm_preds_padded)
    lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds_padded[valid_lstm_idx]) ** 0.5
    print(f"LSTM Test RMSE: {lstm_rmse:.4f}")

    print("Saving results to Excel...")
    results_df = pd.DataFrame({
        'Timestamp': test_df[time_col],
        'True_Target': y_test,
        'SVR_Pred': svr_preds,
        'PLS_Pred': pls_preds,
        'LSTM_Pred': lstm_preds_padded
    })

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output, engine='openpyxl') as writer:
        results_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Pipeline complete. Results saved to {args.output}")
