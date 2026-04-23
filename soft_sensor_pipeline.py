import pandas as pd
import numpy as np
import argparse
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import root_mean_squared_error
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import copy

def load_and_align_data(lab_data_path, rt_data_path):
    # Load data
    lab_df = pd.read_excel(lab_data_path)
    rt_df = pd.read_excel(rt_data_path)

    # Identify time columns automatically by trying to parse the first few rows
    def find_time_col(df):
        for col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                try:
                    pd.to_datetime(df[col].head(10))
                    return col
                except Exception:
                    pass
        # Fallback based on name
        for col in df.columns:
            if 'time' in col.lower() or 'date' in col.lower():
                return col
        raise ValueError("Could not automatically identify time column.")

    lab_time_col = find_time_col(lab_df)
    rt_time_col = find_time_col(rt_df)

    # Convert to datetime and sort (required for merge_asof)
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Align data: lab_df as left (target), rt_df as right (features)
    merged_df = pd.merge_asof(
        lab_df, rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    # Drop rows with NaNs caused by merging
    merged_df = merged_df.dropna().reset_index(drop=True)

    return merged_df, lab_time_col

def prepare_data(df, time_col, target_col):
    # Identify numeric feature columns (excluding time and target)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if target_col in numeric_cols:
        numeric_cols.remove(target_col)

    # Sequential Split (70/15/15)
    n = len(df)
    train_end = int(0.7 * n)
    val_end = int(0.85 * n)

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    # Pearson correlation feature selection on training set only to prevent leakage
    correlations = train_df[numeric_cols].corrwith(train_df[target_col])
    selected_features = correlations[abs(correlations) > 0.1].index.tolist()

    if not selected_features:
        print("Warning: No features with |corr| > 0.1 found. Using all numeric features.")
        selected_features = numeric_cols

    print(f"Selected features: {selected_features}")

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values

    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values

    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    return X_train, y_train, X_val, y_val, X_test, y_test, test_df, selected_features

def train_svr(X_train, y_train, X_val, y_val):
    best_rmse = float('inf')
    best_model = None
    best_params = {}

    # Simple grid search for hyperparameter tuning
    for C in [0.1, 1, 10]:
        for gamma in ['scale', 'auto', 0.1, 1]:
            for kernel in ['rbf', 'linear']:
                model = Pipeline([
                    ('scaler', StandardScaler()),
                    ('svr', SVR(C=C, gamma=gamma, kernel=kernel))
                ])
                model.fit(X_train, y_train)
                preds = model.predict(X_val)
                rmse = root_mean_squared_error(y_val, preds)

                if rmse < best_rmse:
                    best_rmse = rmse
                    best_model = model
                    best_params = {'C': C, 'gamma': gamma, 'kernel': kernel}

    print(f"Best SVR Params: {best_params}, Val RMSE: {best_rmse:.4f}")
    return best_model

def train_pls(X_train, y_train, X_val, y_val):
    best_rmse = float('inf')
    best_model = None
    best_n_components = 1

    max_components = min(X_train.shape[1], X_train.shape[0])
    # Simple grid search
    for n_components in range(1, max_components + 1):
        model = Pipeline([
            ('scaler', StandardScaler()),
            ('pls', PLSRegression(n_components=n_components))
        ])
        model.fit(X_train, y_train)
        preds = model.predict(X_val).flatten()
        rmse = root_mean_squared_error(y_val, preds)

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model
            best_n_components = n_components

    print(f"Best PLS Params: n_components={best_n_components}, Val RMSE: {best_rmse:.4f}")
    return best_model

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :]) # Take the last time step
        return out

def create_sequences(X, y, seq_length):
    xs = []
    ys = []
    for i in range(len(X) - seq_length):
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length])
    if not xs: # Handle case where data is shorter than sequence length
        return np.array([]), np.array([])
    return np.array(xs), np.array(ys)

def train_lstm(X_train_raw, y_train_raw, X_val_raw, y_val_raw, X_test_raw):
    best_val_loss = float('inf')
    best_model_state = None
    best_params = {}
    best_seq_length = None
    best_scaler = None

    # Standardize data first (LSTM is sensitive to scale)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_val_scaled = scaler.transform(X_val_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    for seq_length in [3, 5]:
        X_tr_seq, y_tr_seq = create_sequences(X_train_scaled, y_train_raw, seq_length)
        X_va_seq, y_va_seq = create_sequences(X_val_scaled, y_val_raw, seq_length)

        if len(X_tr_seq) == 0 or len(X_va_seq) == 0:
            continue

        train_dataset = TensorDataset(torch.tensor(X_tr_seq, dtype=torch.float32), torch.tensor(y_tr_seq, dtype=torch.float32))
        val_dataset = TensorDataset(torch.tensor(X_va_seq, dtype=torch.float32), torch.tensor(y_va_seq, dtype=torch.float32))

        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

        for hidden_size in [16, 32]:
            for lr in [0.01, 0.001]:
                model = LSTMModel(input_size=X_train_scaled.shape[1], hidden_size=hidden_size)
                criterion = nn.MSELoss()
                optimizer = torch.optim.Adam(model.parameters(), lr=lr)

                epochs = 50
                for epoch in range(epochs):
                    model.train()
                    for batch_X, batch_y in train_loader:
                        optimizer.zero_grad()
                        outputs = model(batch_X)
                        loss = criterion(outputs.view(-1), batch_y.view(-1))
                        loss.backward()
                        optimizer.step()

                # Evaluate
                model.eval()
                val_loss = 0
                with torch.no_grad():
                    for batch_X, batch_y in val_loader:
                        outputs = model(batch_X)
                        loss = criterion(outputs.view(-1), batch_y.view(-1))
                        val_loss += loss.item() * batch_X.size(0)
                val_loss /= len(val_dataset)
                val_rmse = np.sqrt(val_loss)

                if val_rmse < best_val_loss:
                    best_val_loss = val_rmse
                    best_model_state = copy.deepcopy(model.state_dict())
                    best_params = {'hidden_size': hidden_size, 'lr': lr, 'seq_length': seq_length}
                    best_seq_length = seq_length
                    best_scaler = scaler

    print(f"Best LSTM Params: {best_params}, Val RMSE: {best_val_loss:.4f}")

    # Reconstruct best model
    best_model = LSTMModel(input_size=X_train_raw.shape[1], hidden_size=best_params['hidden_size'])
    best_model.load_state_dict(best_model_state)
    best_model.eval()

    # Prepare test data (need to prepend with some validation data to create the first sequence)
    # To predict the first test sample, we need the last 'seq_length' samples before it.
    X_combined = np.vstack((X_val_raw[-best_seq_length:], X_test_raw))
    X_combined_scaled = best_scaler.transform(X_combined)

    X_te_seq, _ = create_sequences(X_combined_scaled, np.zeros(len(X_combined_scaled)), best_seq_length)

    with torch.no_grad():
        test_preds = best_model(torch.tensor(X_te_seq, dtype=torch.float32)).numpy().flatten()

    return best_model, test_preds

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Soft Sensor Data Pipeline")
    parser.add_argument('lab_data', help="Path to laboratory data file (.xlsx)")
    parser.add_argument('rt_data', help="Path to real-time data file (.xlsx)")
    parser.add_argument('-o', '--output', help="Path to output results (.xlsx)", default="results.xlsx")
    args = parser.parse_args()

    df, time_col = load_and_align_data(args.lab_data, args.rt_data)
    print(f"Data aligned successfully. Total aligned samples: {len(df)}")

    # Find target column (assume it's the first numeric column from lab data not in rt data)
    # Since we don't know the exact name, let's assume it's 'target_yield' or find it
    lab_df_cols = pd.read_excel(args.lab_data).columns
    target_col = [col for col in lab_df_cols if col != time_col and pd.api.types.is_numeric_dtype(df[col])][0]

    print(f"Target column identified as: {target_col}")

    X_train, y_train, X_val, y_val, X_test, y_test, test_df, features = prepare_data(df, time_col, target_col)
    print(f"Data split shapes: Train {X_train.shape}, Val {X_val.shape}, Test {X_test.shape}")

    print("\nTraining SVR...")
    svr_model = train_svr(X_train, y_train, X_val, y_val)

    print("\nTraining PLS...")
    pls_model = train_pls(X_train, y_train, X_val, y_val)

    # Make predictions on test set
    svr_preds = svr_model.predict(X_test)
    pls_preds = pls_model.predict(X_test).flatten()

    print("\nTraining LSTM...")
    lstm_model, lstm_preds = train_lstm(X_train, y_train, X_val, y_val, X_test)

    test_df = test_df.copy()
    test_df['SVR_Prediction'] = svr_preds
    test_df['PLS_Prediction'] = pls_preds

    # LSTM predictions might be shorter due to sequence length, pad with NaN at the beginning
    # In our implementation, we prepended validation data, so lstm_preds should be the same length as X_test
    # Let's double check to be safe
    if len(lstm_preds) < len(test_df):
        padding = np.full(len(test_df) - len(lstm_preds), np.nan)
        test_df['LSTM_Prediction'] = np.concatenate([padding, lstm_preds])
    else:
        test_df['LSTM_Prediction'] = lstm_preds

    print("\n--- Test Set Results ---")
    svr_rmse = root_mean_squared_error(test_df[target_col], test_df['SVR_Prediction'])
    pls_rmse = root_mean_squared_error(test_df[target_col], test_df['PLS_Prediction'])

    # Calculate LSTM RMSE only on non-NaN predictions
    lstm_valid_idx = ~test_df['LSTM_Prediction'].isna()
    lstm_rmse = root_mean_squared_error(
        test_df.loc[lstm_valid_idx, target_col],
        test_df.loc[lstm_valid_idx, 'LSTM_Prediction']
    )

    print(f"SVR Test RMSE: {svr_rmse:.4f}")
    print(f"PLS Test RMSE: {pls_rmse:.4f}")
    print(f"LSTM Test RMSE: {lstm_rmse:.4f}")

    test_df.to_excel(args.output, index=False)
    print(f"\nTest results saved to {args.output}")
