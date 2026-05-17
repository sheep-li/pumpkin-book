import argparse
import pandas as pd
import numpy as np
import copy
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# Function to align data
def align_data(lab_file, rt_file):
    print("Reading data files...")
    lab_df = pd.read_excel(lab_file)
    rt_df = pd.read_excel(rt_file)

    # Simple timestamp detection heuristic
    time_cols_possible = ['time', 'date', 'timestamp', '时间', '日期']

    def find_time_col(df):
        for col in df.columns:
            if str(col).lower() in time_cols_possible:
                return col
        # If not found, try to parse the first column
        return df.columns[0]

    lab_time_col = find_time_col(lab_df)
    rt_time_col = find_time_col(rt_df)

    print(f"Detected time columns: Lab - {lab_time_col}, Real-time - {rt_time_col}")

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df.dropna(subset=[lab_time_col], inplace=True)
    rt_df.dropna(subset=[rt_time_col], inplace=True)

    lab_df.sort_values(by=lab_time_col, inplace=True)
    rt_df.sort_values(by=rt_time_col, inplace=True)

    print("Aligning data using merge_asof...")
    merged_df = pd.merge_asof(
        lab_df, rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    rt_cols_to_check = [col for col in rt_df.columns if col != rt_time_col]
    if len(rt_cols_to_check) > 0:
        merged_df.dropna(subset=rt_cols_to_check, how='all', inplace=True)

    merged_df.ffill(inplace=True)
    merged_df.bfill(inplace=True)

    return merged_df, lab_time_col

# Function for Feature Selection
def select_features(df, target_col):
    print("Performing feature selection based on Pearson correlation...")
    # Select only numeric columns
    numeric_df = df.select_dtypes(include=[np.number])

    if target_col not in numeric_df.columns:
        print(f"Warning: Target column {target_col} is not numeric or not found. Skipping feature selection.")
        return [col for col in df.columns if col != target_col]

    correlations = numeric_df.corr()[target_col].abs()

    # Filter features with correlation > 0.1, excluding target
    selected_features = correlations[correlations > 0.1].index.tolist()
    if target_col in selected_features:
        selected_features.remove(target_col)

    print(f"Selected {len(selected_features)} features.")
    return selected_features

# Splitting data
def split_data(df):
    n = len(df)
    train_end = int(0.7 * n)
    val_end = int(0.85 * n)

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    return train_df, val_df, test_df

# Creating sliding windows for LSTM
def create_sequences(X, y, seq_length):
    xs, ys = [], []
    for i in range(len(X) - seq_length + 1):
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length - 1])
    return np.array(xs), np.array(ys)

# Define PyTorch LSTM Model
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.linear = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.linear(out[:, -1, :])
        return out

def train_lstm(X_train, y_train, X_val, y_val, input_size, param_grid):
    best_loss = float('inf')
    best_model_state = None
    best_params = None

    # Grid search for LSTM
    for hidden_size in param_grid['hidden_size']:
        for lr in param_grid['lr']:
            for seq_length in param_grid['seq_length']:
                print(f"LSTM training with hidden_size={hidden_size}, lr={lr}, seq_length={seq_length}")

                # Reshape for sequence length
                X_train_seq, y_train_seq = create_sequences(X_train, y_train, seq_length)
                X_val_seq, y_val_seq = create_sequences(X_val, y_val, seq_length)

                train_tensor = TensorDataset(torch.Tensor(X_train_seq), torch.Tensor(y_train_seq))
                val_tensor = TensorDataset(torch.Tensor(X_val_seq), torch.Tensor(y_val_seq))

                train_loader = DataLoader(train_tensor, batch_size=32, shuffle=False)
                val_loader = DataLoader(val_tensor, batch_size=32, shuffle=False)

                model = LSTMModel(input_size, hidden_size)
                criterion = nn.MSELoss()
                optimizer = optim.Adam(model.parameters(), lr=lr)

                epochs = 50
                patience = 5
                patience_counter = 0
                local_best_val_loss = float('inf')

                for epoch in range(epochs):
                    model.train()
                    for batch_X, batch_y in train_loader:
                        optimizer.zero_grad()
                        outputs = model(batch_X)
                        loss = criterion(outputs.view(-1), batch_y.view(-1))
                        loss.backward()
                        optimizer.step()

                    model.eval()
                    val_loss = 0
                    with torch.no_grad():
                        for batch_X, batch_y in val_loader:
                            outputs = model(batch_X)
                            val_loss += criterion(outputs.view(-1), batch_y.view(-1)).item()

                    val_loss /= len(val_loader)

                    if val_loss < local_best_val_loss:
                        local_best_val_loss = val_loss
                        patience_counter = 0
                        best_local_model_state = copy.deepcopy(model.state_dict())
                    else:
                        patience_counter += 1
                        if patience_counter >= patience:
                            break

                if local_best_val_loss < best_loss:
                    best_loss = local_best_val_loss
                    best_model_state = copy.deepcopy(best_local_model_state)
                    best_params = {'hidden_size': hidden_size, 'lr': lr, 'seq_length': seq_length}

    print(f"Best LSTM params: {best_params}")
    best_model = LSTMModel(input_size, best_params['hidden_size'])
    best_model.load_state_dict(best_model_state)
    return best_model, best_params

def main():
    parser = argparse.ArgumentParser(description='Soft Sensor Pipeline')
    parser.add_argument('lab_file', type=str, help='Path to lab data .xlsx file')
    parser.add_argument('rt_file', type=str, help='Path to real-time data .xlsx file')
    parser.add_argument('-o', '--output', type=str, default='output.xlsx', help='Output results file name')
    args = parser.parse_args()

    merged_df, time_col = align_data(args.lab_file, args.rt_file)

    # Assume lab data's second column (or the first numeric non-time column) is target if not specified
    numeric_cols = merged_df.select_dtypes(include=[np.number]).columns
    target_col = None
    for col in numeric_cols:
        if col != time_col:
            target_col = col
            break

    if not target_col:
        raise ValueError("Could not automatically determine target column.")

    print(f"Using target column: {target_col}")

    train_df, val_df, test_df = split_data(merged_df)

    selected_features = select_features(train_df, target_col)

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values

    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values

    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    # Predefined split for GridSearch
    test_fold = [-1] * len(X_train) + [0] * len(X_val)
    ps = PredefinedSplit(test_fold)

    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))

    print("Training SVR...")
    svr_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto', 0.1, 0.01]
    }

    # Use standard 3-fold if predefined split fails
    cv_strategy = ps if len(X_val) > 0 else 3
    svr_grid = GridSearchCV(svr_pipe, svr_param_grid, cv=cv_strategy, scoring='neg_mean_squared_error')
    svr_grid.fit(X_train_val, y_train_val)

    print(f"Best SVR Params: {svr_grid.best_params_}")
    svr_preds = svr_grid.predict(X_test)
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5

    print("Training PLS...")
    pls_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])

    max_components = min(len(selected_features), len(X_train_val))
    pls_param_grid = {
        'pls__n_components': list(range(1, max_components + 1))
    }

    pls_grid = GridSearchCV(pls_pipe, pls_param_grid, cv=cv_strategy, scoring='neg_mean_squared_error')
    pls_grid.fit(X_train_val, y_train_val)
    print(f"Best PLS Params: {pls_grid.best_params_}")
    pls_preds = pls_grid.predict(X_test).flatten()
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    print("Training LSTM...")
    # Scale data for LSTM
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    lstm_param_grid = {
        'hidden_size': [16, 32],
        'lr': [0.01, 0.001],
        'seq_length': [3, 5]
    }

    best_lstm, best_lstm_params = train_lstm(X_train_scaled, y_train, X_val_scaled, y_val, len(selected_features), lstm_param_grid)

    # Evaluate LSTM on test set
    seq_length = best_lstm_params['seq_length']
    X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test, seq_length)

    best_lstm.eval()
    with torch.no_grad():
        lstm_preds_seq = best_lstm(torch.Tensor(X_test_seq)).view(-1).numpy()

    # Pad lstm_preds to align with test set size
    lstm_preds = np.full(len(y_test), np.nan)
    lstm_preds[seq_length - 1:] = lstm_preds_seq

    valid_lstm_idx = ~np.isnan(lstm_preds)
    lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5

    print("\n--- Test RMSE Results ---")
    print(f"SVR RMSE: {svr_rmse:.4f}")
    print(f"PLS RMSE: {pls_rmse:.4f}")
    print(f"LSTM RMSE: {lstm_rmse:.4f}")

    results_df = test_df[[time_col, target_col]].copy()
    results_df['SVR_Prediction'] = svr_preds
    results_df['PLS_Prediction'] = pls_preds
    results_df['LSTM_Prediction'] = lstm_preds

    results_df.to_excel(args.output, index=False)
    print(f"\nResults saved to {args.output}")

if __name__ == '__main__':
    main()
