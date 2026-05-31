import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import copy
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.metrics import mean_squared_error

def detect_time_column(df):
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if col.lower() in common_names:
            return col

    # Try parsing
    for col in df.columns:
        if df[col].dtype in ['int64', 'float64']:
            continue # Skip numeric types explicitly as per guidelines
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except:
            pass
    raise ValueError("Could not automatically detect time column.")

def align_data(lab_df, rt_df):
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    # Convert to datetime if not already
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Drop NaT in time columns
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort dataframes
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Note: Using explicit left_on and right_on instead of renaming to avoid issues
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]

    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    return merged_df, lab_time_col

def split_and_select_features(df, time_col, target_col):
    # Determine the target column (assuming it's the first numeric column in lab_df after time)
    # If a specific target column is required, it should be passed or detected.
    # For now, we'll try to guess if target_col is not provided.

    n = len(df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    # Feature selection on training set
    numeric_train = train_df.select_dtypes(include=[np.number])
    if target_col not in numeric_train.columns:
        raise ValueError(f"Target column '{target_col}' not found or not numeric.")

    correlations = numeric_train.corr()[target_col].abs()
    selected_features = correlations[correlations > 0.1].index.tolist()
    if target_col in selected_features:
        selected_features.remove(target_col)

    if not selected_features:
        print("Warning: No features selected with correlation > 0.1. Using all numeric features.")
        selected_features = [c for c in numeric_train.columns if c != target_col]

    return train_df, val_df, test_df, selected_features

def train_svr(train_df, val_df, features, target):
    X_train = train_df[features].values
    y_train = train_df[target].values
    X_val = val_df[features].values
    y_val = val_df[target].values

    # Combine for PredefinedSplit
    X_combined = np.vstack((X_train, X_val))
    y_combined = np.concatenate((y_train, y_val))
    test_fold = np.concatenate([-1 * np.ones(len(X_train)), np.zeros(len(X_val))])
    ps = PredefinedSplit(test_fold)

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])

    param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto', 0.1, 1]
    }

    grid_search = GridSearchCV(pipeline, param_grid, cv=ps, scoring='neg_mean_squared_error')
    grid_search.fit(X_combined, y_combined)
    print(f"Best SVR parameters: {grid_search.best_params_}")
    return grid_search.best_estimator_

def train_pls(train_df, val_df, features, target):
    X_train = train_df[features].values
    y_train = train_df[target].values
    X_val = val_df[features].values
    y_val = val_df[target].values

    # Combine for PredefinedSplit
    X_combined = np.vstack((X_train, X_val))
    y_combined = np.concatenate((y_train, y_val))
    test_fold = np.concatenate([-1 * np.ones(len(X_train)), np.zeros(len(X_val))])
    ps = PredefinedSplit(test_fold)

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])

    max_comp = min(len(features), len(X_combined))
    param_grid = {
        'pls__n_components': range(1, max_comp + 1)
    }

    grid_search = GridSearchCV(pipeline, param_grid, cv=ps, scoring='neg_mean_squared_error')
    grid_search.fit(X_combined, y_combined)
    print(f"Best PLS parameters: {grid_search.best_params_}")
    return grid_search.best_estimator_

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def create_sequences(features_data, target_data, seq_length):
    xs = []
    ys = []
    for i in range(len(features_data) - seq_length + 1):
        xs.append(features_data[i:(i + seq_length)])
        ys.append(target_data[i + seq_length - 1])
    return np.array(xs), np.array(ys)

def train_lstm(train_df, val_df, features, target):
    # Standardize first
    scaler = StandardScaler()

    # Scale train and val
    X_train_scaled = scaler.fit_transform(train_df[features].values)
    y_train = train_df[target].values
    X_val_scaled = scaler.transform(val_df[features].values)
    y_val = val_df[target].values

    # Simple grid search over hyperparameters
    seq_lengths = [3, 5]
    hidden_sizes = [16, 32]
    lrs = [0.01, 0.001]

    best_val_loss = float('inf')
    best_model = None
    best_scaler = scaler
    best_seq_length = 3
    best_params = {}

    for seq_length in seq_lengths:
        if len(X_train_scaled) < seq_length or len(X_val_scaled) < seq_length:
            continue

        X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train, seq_length)
        X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val, seq_length)

        train_data = TensorDataset(torch.from_numpy(X_train_seq).float(), torch.from_numpy(y_train_seq).float())
        val_data = TensorDataset(torch.from_numpy(X_val_seq).float(), torch.from_numpy(y_val_seq).float())

        train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_data, batch_size=32, shuffle=False)

        for hidden_size in hidden_sizes:
            for lr in lrs:
                model = LSTMModel(input_size=len(features), hidden_size=hidden_size)
                criterion = nn.MSELoss()
                optimizer = torch.optim.Adam(model.parameters(), lr=lr)

                epochs = 50
                patience = 5
                patience_counter = 0
                local_best_val_loss = float('inf')
                local_best_model_state = None

                for epoch in range(epochs):
                    model.train()
                    for batch_x, batch_y in train_loader:
                        optimizer.zero_grad()
                        outputs = model(batch_x)
                        loss = criterion(outputs.view(-1), batch_y.view(-1))
                        loss.backward()
                        optimizer.step()

                    model.eval()
                    val_loss = 0
                    with torch.no_grad():
                        for batch_x, batch_y in val_loader:
                            outputs = model(batch_x)
                            val_loss += criterion(outputs.view(-1), batch_y.view(-1)).item()
                    val_loss /= len(val_loader)

                    if val_loss < local_best_val_loss:
                        local_best_val_loss = val_loss
                        local_best_model_state = copy.deepcopy(model.state_dict())
                        patience_counter = 0
                    else:
                        patience_counter += 1
                        if patience_counter >= patience:
                            break

                if local_best_val_loss < best_val_loss:
                    best_val_loss = local_best_val_loss
                    best_model = LSTMModel(input_size=len(features), hidden_size=hidden_size)
                    best_model.load_state_dict(local_best_model_state)
                    best_seq_length = seq_length
                    best_params = {'seq_length': seq_length, 'hidden_size': hidden_size, 'lr': lr}

    print(f"Best LSTM parameters: {best_params}")
    return best_model, best_scaler, best_seq_length


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Soft Sensor Pipeline")
    parser.add_argument("lab_data_file", help="Path to laboratory data xlsx")
    parser.add_argument("rt_data_file", help="Path to real-time data xlsx")
    parser.add_argument("-o", "--output_file", default="output.xlsx", help="Output xlsx file")
    args = parser.parse_args()

    print(f"Loading data from {args.lab_data_file} and {args.rt_data_file}...")
    lab_df = pd.read_excel(args.lab_data_file)
    rt_df = pd.read_excel(args.rt_data_file)

    print("Aligning data...")
    merged_df, time_col = align_data(lab_df, rt_df)
    print(f"Aligned dataframe shape: {merged_df.shape}")

    # For this script, we need to guess the target column.
    # Usually it's in the lab_df. Let's pick the first numeric column from lab_df.
    lab_numeric_cols = lab_df.select_dtypes(include=[np.number]).columns.tolist()
    if not lab_numeric_cols:
        raise ValueError("No numeric columns found in lab data to use as target.")
    target_col = lab_numeric_cols[0]

    # Pre-fill missing values
    merged_df = merged_df.ffill().bfill()

    print(f"Splitting data and selecting features (Target: {target_col})...")
    train_df, val_df, test_df, selected_features = split_and_select_features(merged_df, time_col, target_col)
    print(f"Selected features: {selected_features}")

    print("Training SVR...")
    svr_model = train_svr(train_df, val_df, selected_features, target_col)

    print("Training PLS...")
    pls_model = train_pls(train_df, val_df, selected_features, target_col)

    print("Training LSTM...")
    lstm_model, lstm_scaler, lstm_seq_length = train_lstm(train_df, val_df, selected_features, target_col)

    print("Evaluating models on test set...")
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values
    test_time = test_df[time_col].values

    # SVR predictions
    svr_preds = svr_model.predict(X_test)
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5

    # PLS predictions
    pls_preds = pls_model.predict(X_test).flatten()
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    # LSTM predictions
    X_test_scaled = lstm_scaler.transform(X_test)
    if len(X_test_scaled) >= lstm_seq_length:
        X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test, lstm_seq_length)
        lstm_model.eval()
        with torch.no_grad():
            lstm_preds_seq = lstm_model(torch.from_numpy(X_test_seq).float()).numpy().flatten()

        lstm_rmse = mean_squared_error(y_test_seq, lstm_preds_seq) ** 0.5

        # Pad LSTM predictions to match test_df length
        lstm_preds = np.full(len(X_test), np.nan)
        lstm_preds[lstm_seq_length - 1:] = lstm_preds_seq
    else:
        print("Warning: Test set too short for LSTM sequence length.")
        lstm_preds = np.full(len(X_test), np.nan)
        lstm_rmse = np.nan

    print(f"Test RMSE - SVR: {svr_rmse:.4f}, PLS: {pls_rmse:.4f}, LSTM: {lstm_rmse:.4f}")

    print(f"Saving results to {args.output_file}...")

    preds_df = pd.DataFrame({
        'Timestamp': test_time,
        'True_Value': y_test,
        'SVR_Pred': svr_preds,
        'PLS_Pred': pls_preds,
        'LSTM_Pred': lstm_preds
    })

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output_file) as writer:
        preds_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print("Pipeline completed successfully!")
