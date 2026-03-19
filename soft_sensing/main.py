import argparse
import pandas as pd
import numpy as np
import copy
import sys
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV, PredefinedSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

def get_time_col(df):
    """
    Automatically detects the time column based on common headers or datetime dtype.
    """
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    time_keywords = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if any(keyword in str(col).lower() for keyword in time_keywords):
            # try to convert to datetime
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except Exception:
                pass
    return None

def load_data(lab_file, rt_file):
    print(f"Loading lab data from {lab_file}...")
    df_lab = pd.read_excel(lab_file)
    print(f"Loading real-time data from {rt_file}...")
    df_rt = pd.read_excel(rt_file)

    lab_time_col = get_time_col(df_lab)
    rt_time_col = get_time_col(df_rt)

    if lab_time_col is None:
        raise ValueError("Could not automatically detect time column in lab data.")
    if rt_time_col is None:
        raise ValueError("Could not automatically detect time column in real-time data.")

    print(f"Detected lab time column: {lab_time_col}")
    print(f"Detected rt time column: {rt_time_col}")

    df_lab.rename(columns={lab_time_col: 'time'}, inplace=True)
    df_rt.rename(columns={rt_time_col: 'time'}, inplace=True)

    # Sort by time before merging
    df_lab.sort_values(by='time', inplace=True)
    df_rt.sort_values(by='time', inplace=True)

    return df_lab, df_rt

def align_data(df_lab, df_rt):
    print("Aligning data using nearest timestamps...")
    # Align lab data to the nearest real-time data timestamp
    # Assuming df_lab has fewer, less frequent rows
    df_aligned = pd.merge_asof(df_lab, df_rt, on='time', direction='nearest')
    return df_aligned

def select_features(df, target_col, threshold=0.1):
    print(f"Selecting features correlated with {target_col}...")

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in aligned data.")

    numeric_df = df.select_dtypes(include=[np.number])
    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column '{target_col}' must be numeric.")

    correlations = numeric_df.corrwith(numeric_df[target_col])

    # Drop the target column itself from features
    correlations = correlations.drop(target_col)

    # Select features with absolute correlation >= threshold
    selected_features = correlations[abs(correlations) >= threshold].index.tolist()

    print(f"Selected {len(selected_features)} features based on Pearson correlation >= {threshold}")
    return selected_features

def split_data(df, features, target_col):
    """Sequentially split time-series data into 70% train, 15% val, 15% test"""
    print("Splitting data sequentially (70% train, 15% val, 15% test)...")

    n_samples = len(df)
    train_end = int(n_samples * 0.7)
    val_end = int(n_samples * 0.85)

    X = df[features].values
    y = df[target_col].values

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    time_test = df['time'].iloc[val_end:].values

    return X_train, y_train, X_val, y_val, X_test, y_test, time_test

def train_svr(X_train, y_train, X_val, y_val):
    print("Training SVR...")
    # Use PredefinedSplit for validation in GridSearchCV
    # train indices are -1, val indices are 0
    test_fold = np.concatenate([np.full(len(X_train), -1), np.zeros(len(X_val))])
    ps = PredefinedSplit(test_fold)

    X_combined = np.vstack((X_train, X_val))
    y_combined = np.concatenate((y_train, y_val))

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])

    param_grid = {
        'svr__C': [0.1, 1, 10, 100],
        'svr__gamma': ['scale', 'auto', 0.1, 0.01],
        'svr__kernel': ['rbf', 'linear']
    }

    grid = GridSearchCV(pipeline, param_grid, cv=ps, scoring='neg_root_mean_squared_error')
    grid.fit(X_combined, y_combined)

    print(f"Best SVR params: {grid.best_params_}")
    print(f"Best SVR Validation RMSE: {-grid.best_score_:.4f}")

    return grid.best_estimator_

def train_pls(X_train, y_train, X_val, y_val):
    print("Training PLS...")
    test_fold = np.concatenate([np.full(len(X_train), -1), np.zeros(len(X_val))])
    ps = PredefinedSplit(test_fold)

    X_combined = np.vstack((X_train, X_val))
    y_combined = np.concatenate((y_train, y_val))

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])

    max_comp = min(X_train.shape[1], 10)
    param_grid = {
        'pls__n_components': list(range(1, max_comp + 1))
    }

    grid = GridSearchCV(pipeline, param_grid, cv=ps, scoring='neg_root_mean_squared_error')
    grid.fit(X_combined, y_combined)

    print(f"Best PLS params: {grid.best_params_}")
    print(f"Best PLS Validation RMSE: {-grid.best_score_:.4f}")

    return grid.best_estimator_

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def train_lstm(X_train, y_train, X_val, y_val):
    print("Training PyTorch LSTM...")

    # Scale data for neural network
    scaler_X = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_val_scaled = scaler_X.transform(X_val)

    scaler_y = StandardScaler()
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1))
    y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1))

    # Reshape for LSTM: (batch, seq_len, features)
    # We treat each row as a sequence of length 1 for simplicity in this baseline,
    # or you could implement proper sequence windowing. We'll stick to basic (N, 1, F)
    X_train_t = torch.FloatTensor(X_train_scaled).unsqueeze(1)
    y_train_t = torch.FloatTensor(y_train_scaled)
    X_val_t = torch.FloatTensor(X_val_scaled).unsqueeze(1)
    y_val_t = torch.FloatTensor(y_val_scaled)

    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    input_size = X_train.shape[1]

    # Hyperparameter search space (simplified)
    hidden_sizes = [16, 32, 64]
    lrs = [0.01, 0.001]

    best_val_rmse = float('inf')
    best_model_state = None
    best_params = {}

    criterion = nn.MSELoss()

    for hidden_size in hidden_sizes:
        for lr in lrs:
            model = LSTMModel(input_size, hidden_size)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)

            patience = 10
            patience_counter = 0
            local_best_val_loss = float('inf')
            local_best_state = None

            epochs = 100
            for epoch in range(epochs):
                model.train()
                for batch_X, batch_y in train_loader:
                    optimizer.zero_grad()
                    outputs = model(batch_X)
                    loss = criterion(outputs, batch_y)
                    loss.backward()
                    optimizer.step()

                model.eval()
                with torch.no_grad():
                    val_outputs = model(X_val_t)
                    val_loss = criterion(val_outputs, y_val_t).item()

                if val_loss < local_best_val_loss:
                    local_best_val_loss = val_loss
                    local_best_state = copy.deepcopy(model.state_dict())
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        break

            # Check if this hyperparameter combo is the overall best
            if local_best_val_loss < best_val_rmse:
                best_val_rmse = local_best_val_loss
                best_model_state = copy.deepcopy(local_best_state)
                best_params = {'hidden_size': hidden_size, 'lr': lr}

    print(f"Best LSTM params: {best_params}")

    # Reconstruct best model and calculate real RMSE
    best_model = LSTMModel(input_size, best_params['hidden_size'])
    best_model.load_state_dict(best_model_state)
    best_model.eval()

    with torch.no_grad():
        val_preds_scaled = best_model(X_val_t).numpy()
    val_preds = scaler_y.inverse_transform(val_preds_scaled)
    real_val_rmse = np.sqrt(mean_squared_error(y_val, val_preds))
    print(f"Best LSTM Validation RMSE: {real_val_rmse:.4f}")

    return best_model, scaler_X, scaler_y

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Data Alignment and Modeling Pipeline")
    parser.add_argument('lab_data_file', help="Path to laboratory data Excel file")
    parser.add_argument('rt_data_file', help="Path to real-time data Excel file")
    parser.add_argument('target_col', nargs='?', default=None, help="Target column name to predict")
    parser.add_argument('-o', '--output', dest='output_file', required=True, help="Path to output Excel file")

    args = parser.parse_args()

    print(f"Starting Soft Sensing Pipeline...")

    try:
        df_lab, df_rt = load_data(args.lab_data_file, args.rt_data_file)
    except Exception as e:
        print(f"Error loading data: {e}")
        sys.exit(1)

    print("Data loading complete.")

    df_aligned = align_data(df_lab, df_rt)

    target_col = args.target_col
    if target_col is None:
        # Default to the first numeric column from lab data that is not time
        numeric_lab_cols = df_lab.select_dtypes(include=[np.number]).columns
        if len(numeric_lab_cols) > 0:
            target_col = numeric_lab_cols[0]
            print(f"No target column specified. Defaulting to first numeric lab column: {target_col}")
        else:
            print("No numeric columns found in lab data to use as target.")
            sys.exit(1)

    try:
        features = select_features(df_aligned, target_col)
    except Exception as e:
        print(f"Error selecting features: {e}")
        sys.exit(1)

    if not features:
        print("No features selected. Try lowering the correlation threshold.")
        sys.exit(1)

    print(f"Selected features: {features}")

    # 3. Split data
    X_train, y_train, X_val, y_val, X_test, y_test, time_test = split_data(df_aligned, features, target_col)

    # 4 & 5. Train models with hyperparameter tuning
    svr_model = train_svr(X_train, y_train, X_val, y_val)
    pls_model = train_pls(X_train, y_train, X_val, y_val)
    lstm_model, lstm_scaler_X, lstm_scaler_y = train_lstm(X_train, y_train, X_val, y_val)

    # 6. Evaluate on test set
    print("\nEvaluating models on Test Set...")

    svr_preds = svr_model.predict(X_test)
    svr_rmse = np.sqrt(mean_squared_error(y_test, svr_preds))
    print(f"SVR Test RMSE: {svr_rmse:.4f}")

    pls_preds = pls_model.predict(X_test).flatten()
    pls_rmse = np.sqrt(mean_squared_error(y_test, pls_preds))
    print(f"PLS Test RMSE: {pls_rmse:.4f}")

    lstm_model.eval()
    with torch.no_grad():
        X_test_scaled = lstm_scaler_X.transform(X_test)
        X_test_t = torch.FloatTensor(X_test_scaled).unsqueeze(1)
        lstm_preds_scaled = lstm_model(X_test_t).numpy()
        lstm_preds = lstm_scaler_y.inverse_transform(lstm_preds_scaled).flatten()
    lstm_rmse = np.sqrt(mean_squared_error(y_test, lstm_preds))
    print(f"LSTM Test RMSE: {lstm_rmse:.4f}")

    # 7. Output to Excel
    print(f"\nSaving results to {args.output_file}...")

    results_df = pd.DataFrame({
        'time': time_test,
        'Actual': y_test,
        'SVR_Prediction': svr_preds,
        'PLS_Prediction': pls_preds,
        'LSTM_Prediction': lstm_preds
    })

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    try:
        with pd.ExcelWriter(args.output_file) as writer:
            results_df.to_excel(writer, sheet_name='Test_Predictions', index=False)
            metrics_df.to_excel(writer, sheet_name='Test_Metrics', index=False)
        print("Done!")
    except Exception as e:
        print(f"Error saving to Excel: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
