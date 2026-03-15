import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

def detect_time_column(df, file_name):
    time_cols = ['time', 'date', '时间', '日期']
    for col in df.columns:
        if col.lower() in time_cols:
            return col

    # Check if any column is already datetime
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    raise ValueError(f"Could not automatically detect a time column in {file_name}. "
                     f"Please ensure one of the columns is named one of {time_cols} or is of datetime type.")

def load_and_align_data(lab_file, rt_file, target_col_name=None):
    lab_df = pd.read_excel(lab_file)
    rt_df = pd.read_excel(rt_file)

    lab_time_col = detect_time_column(lab_df, "laboratory data")
    rt_time_col = detect_time_column(rt_df, "real-time data")

    # Ensure time columns are datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort by time for merge_asof
    lab_df = lab_df.sort_values(by=lab_time_col).dropna(subset=[lab_time_col])
    rt_df = rt_df.sort_values(by=rt_time_col).dropna(subset=[rt_time_col])

    # If target_col_name is not specified, try to pick the first non-time column
    if target_col_name is None:
        possible_targets = [c for c in lab_df.columns if c != lab_time_col]
        if not possible_targets:
            raise ValueError("No target column found in laboratory data.")
        target_col_name = possible_targets[0]
        print(f"Target column not specified. Automatically selected '{target_col_name}'.")
    else:
        if target_col_name not in lab_df.columns:
             raise ValueError(f"Target column '{target_col_name}' not found in laboratory data.")

    # Drop NA in target column
    lab_df = lab_df.dropna(subset=[target_col_name])

    # Align real-time data to lab data
    # We want to find the nearest real-time reading for each lab sample
    aligned_df = pd.merge_asof(
        lab_df[[lab_time_col, target_col_name]],
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='nearest'
    )

    # Drop the right time col if they are different names
    if lab_time_col != rt_time_col and rt_time_col in aligned_df.columns:
        aligned_df = aligned_df.drop(columns=[rt_time_col])

    # rename lab_time_col to 'time' for consistency
    aligned_df = aligned_df.rename(columns={lab_time_col: 'time'})

    # Fill NAs if any from merge
    aligned_df = aligned_df.dropna()

    return aligned_df, target_col_name

def select_features(df, target_col, top_n=10, corr_threshold=0.1):
    """
    Selects features based on their absolute correlation with the target column.
    """
    # Exclude time column and target column from feature list
    feature_cols = [col for col in df.columns if col not in ['time', target_col]]

    if not feature_cols:
        raise ValueError("No feature columns available for selection.")

    # Calculate correlations
    correlations = {}
    for col in feature_cols:
        # check if numeric
        if pd.api.types.is_numeric_dtype(df[col]):
            corr = df[target_col].corr(df[col])
            correlations[col] = abs(corr)

    if not correlations:
        raise ValueError("No numeric feature columns available to compute correlation.")

    # Sort by absolute correlation
    sorted_features = sorted(correlations.items(), key=lambda item: item[1], reverse=True)

    # Filter by threshold and top N
    selected_features = []
    for f, c in sorted_features:
        if pd.isna(c):
            continue
        if c >= corr_threshold:
            selected_features.append(f)
            if len(selected_features) >= top_n:
                break

    if not selected_features:
        print("Warning: No features met the correlation threshold. Falling back to top 3 features.")
        selected_features = [f for f, c in sorted_features[:3] if not pd.isna(c)]

    print(f"Selected {len(selected_features)} features based on correlation with {target_col}: {selected_features}")

    return ['time', target_col] + selected_features

def split_data(df, target_col):
    """
    Sequentially splits data into 70% training, 15% validation, and 15% testing sets.
    """
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    features = [col for col in df.columns if col not in ['time', target_col]]

    # Extract numpy arrays
    X_train = train_df[features].values
    y_train = train_df[target_col].values

    X_val = val_df[features].values
    y_val = val_df[target_col].values

    X_test = test_df[features].values
    y_test = test_df[target_col].values

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    print(f"Data split: Train ({len(train_df)}), Val ({len(val_df)}), Test ({len(test_df)})")

    return X_train_scaled, y_train, X_val_scaled, y_val, X_test_scaled, y_test, test_df

def train_pls(X_train, y_train, X_val, y_val):
    """
    Trains and tunes PLSRegression over the number of components using the validation set.
    """
    max_components = min(X_train.shape[1], 10) # limit to avoid warning
    best_rmse = float('inf')
    best_model = None
    best_n_components = 1

    # Needs at least 1 component, max is number of features
    if max_components < 1:
        print("Warning: Not enough features for PLS. Using default configuration.")
        best_model = PLSRegression(n_components=1)
        best_model.fit(X_train, y_train)
        return best_model

    for n_components in range(1, max_components + 1):
        model = PLSRegression(n_components=n_components)
        model.fit(X_train, y_train)

        preds = model.predict(X_val)
        rmse = np.sqrt(mean_squared_error(y_val, preds))

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model
            best_n_components = n_components

    print(f"Best PLS Model: n_components={best_n_components}, Val RMSE={best_rmse:.4f}")
    return best_model

def train_svr(X_train, y_train, X_val, y_val):
    """
    Trains and tunes SVR using grid search evaluated on the validation set.
    """
    C_params = [0.1, 1, 10, 100]
    gamma_params = ['scale', 'auto', 0.1, 0.01]
    epsilon_params = [0.01, 0.1, 0.2]

    best_rmse = float('inf')
    best_model = None
    best_params = {}

    for C in C_params:
        for gamma in gamma_params:
            for epsilon in epsilon_params:
                model = SVR(kernel='rbf', C=C, gamma=gamma, epsilon=epsilon)
                model.fit(X_train, y_train)

                preds = model.predict(X_val)
                rmse = np.sqrt(mean_squared_error(y_val, preds))

                if rmse < best_rmse:
                    best_rmse = rmse
                    best_model = model
                    best_params = {'C': C, 'gamma': gamma, 'epsilon': epsilon}

    print(f"Best SVR Model: {best_params}, Val RMSE={best_rmse:.4f}")
    return best_model

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])  # take the last time step output
        return out

def train_lstm(X_train, y_train, X_val, y_val):
    """
    Trains and tunes an LSTM model using PyTorch over a set of hyperparameters.
    """
    # reshape data for LSTM: (batch_size, seq_len, input_size)
    # since we don't have explicit time sequences prepared, we'll treat each sample as a seq_len=1
    X_train_t = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
    X_val_t = torch.tensor(X_val, dtype=torch.float32).unsqueeze(1)
    y_val_t = torch.tensor(y_val, dtype=torch.float32).view(-1, 1)

    input_size = X_train.shape[1]
    hidden_sizes = [16, 32, 64]
    lrs = [0.01, 0.001]
    num_epochs = 100

    best_rmse = float('inf')
    best_model = None
    best_params = {}

    criterion = nn.MSELoss()

    for hidden_size in hidden_sizes:
        for lr in lrs:
            model = LSTMModel(input_size, hidden_size)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)

            # training loop
            for epoch in range(num_epochs):
                model.train()
                optimizer.zero_grad()
                outputs = model(X_train_t)
                loss = criterion(outputs, y_train_t)
                loss.backward()
                optimizer.step()

            # evaluate on val set
            model.eval()
            with torch.no_grad():
                val_preds = model(X_val_t)
                val_loss = criterion(val_preds, y_val_t)
                rmse = torch.sqrt(val_loss).item()

            if rmse < best_rmse:
                best_rmse = rmse
                best_model = model
                best_params = {'hidden_size': hidden_size, 'lr': lr}

    print(f"Best LSTM Model: {best_params}, Val RMSE={best_rmse:.4f}")

    # Return a wrapper object that matches sklearn interface
    class SklearnWrapper:
        def __init__(self, model):
            self.model = model
        def predict(self, X):
            self.model.eval()
            X_t = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
            with torch.no_grad():
                preds = self.model(X_t)
            return preds.numpy().flatten()

    return SklearnWrapper(best_model)

def parse_args():
    parser = argparse.ArgumentParser(description="Soft sensing model builder and evaluator")
    parser.add_argument("lab_data_file", help="Path to the laboratory data Excel file")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file")
    parser.add_argument("target_col", nargs="?", default=None, help="Name of the target column in the lab data")
    parser.add_argument("-o", "--output", dest="output_file", required=True, help="Path to save the output Excel file")
    return parser.parse_args()

def main():
    args = parse_args()

    print("Loading and aligning data...")
    aligned_df, target_col = load_and_align_data(args.lab_data_file, args.rt_data_file, args.target_col)

    print(f"Aligned dataframe shape: {aligned_df.shape}")
    print(f"Target column: {target_col}")

    print("Selecting features...")
    selected_df = aligned_df[select_features(aligned_df, target_col)]
    print(f"Selected dataframe shape: {selected_df.shape}")

    print("Splitting data...")
    X_train, y_train, X_val, y_val, X_test, y_test, test_df = split_data(selected_df, target_col)

    print("\nTraining and tuning PLS model...")
    pls_model = train_pls(X_train, y_train, X_val, y_val)

    print("\nTraining and tuning SVR model...")
    svr_model = train_svr(X_train, y_train, X_val, y_val)

    print("\nTraining and tuning LSTM model...")
    lstm_model = train_lstm(X_train, y_train, X_val, y_val)

    print("\nEvaluating models on test set...")
    pls_preds = pls_model.predict(X_test).flatten()
    svr_preds = svr_model.predict(X_test).flatten()
    lstm_preds = lstm_model.predict(X_test).flatten()

    pls_rmse = np.sqrt(mean_squared_error(y_test, pls_preds))
    svr_rmse = np.sqrt(mean_squared_error(y_test, svr_preds))
    lstm_rmse = np.sqrt(mean_squared_error(y_test, lstm_preds))

    print(f"Test RMSE - PLS: {pls_rmse:.4f}, SVR: {svr_rmse:.4f}, LSTM: {lstm_rmse:.4f}")

    print(f"\nSaving results to {args.output_file}...")

    # Store predictions in the test dataframe
    results_df = test_df.copy()
    results_df['PLS_Pred'] = pls_preds
    results_df['SVR_Pred'] = svr_preds
    results_df['LSTM_Pred'] = lstm_preds

    # Create a metrics dataframe
    metrics_df = pd.DataFrame({
        'Model': ['PLS', 'SVR', 'LSTM'],
        'Test_RMSE': [pls_rmse, svr_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output_file) as writer:
        results_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print("Done!")

if __name__ == "__main__":
    main()
