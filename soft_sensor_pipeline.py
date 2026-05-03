import argparse
import pandas as pd
import numpy as np
import copy
import argparse

def find_time_column(df):
    for col in df.columns:
        if isinstance(col, str) and col.lower() in ['time', 'date', 'timestamp', 'datetime']:
            return col

    # Try parsing first 10 rows
    for col in df.columns:
        if df[col].dtype in ['int64', 'float64', 'int32', 'float32']:
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except Exception:
            continue
    raise ValueError("Could not find a valid time column in the dataframe")

def load_and_align_data(lab_file, rt_file):
    print("Loading data...")
    lab_df = pd.read_excel(lab_file)
    rt_df = pd.read_excel(rt_file)

    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(by=lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(by=rt_time_col)

    print("Aligning data...")
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    rt_cols_to_check = [c + '_rt' if c in lab_df.columns else c for c in rt_df.columns if c != rt_time_col]
    merged_df = merged_df.dropna(subset=rt_cols_to_check, how='all').reset_index(drop=True)

    return merged_df, lab_time_col, rt_time_col, rt_cols_to_check


def split_and_select_features(merged_df, target_col='target'):
    print("Splitting data and selecting features...")
    n = len(merged_df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = merged_df.iloc[:train_end]
    val_df = merged_df.iloc[train_end:val_end]
    test_df = merged_df.iloc[val_end:]

    # Feature selection on training set
    numeric_train = train_df.select_dtypes(include=[np.number])
    if target_col not in numeric_train.columns:
        raise ValueError(f"Target column '{target_col}' not found or not numeric.")

    corr_matrix = numeric_train.corr()
    target_corr = corr_matrix[target_col].abs()

    # Select features with correlation > 0.1
    selected_features = target_corr[target_corr > 0.1].index.tolist()
    selected_features.remove(target_col)

    print(f"Selected {len(selected_features)} features based on Pearson correlation.")

    return train_df, val_df, test_df, selected_features


from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.metrics import root_mean_squared_error

def train_evaluate_sklearn_models(train_df, val_df, test_df, features, target_col):
    print("Training SVR and PLS models...")
    X_train, y_train = train_df[features], train_df[target_col]
    X_val, y_val = val_df[features], val_df[target_col]
    X_test, y_test = test_df[features], test_df[target_col]

    # Combine train and val for PredefinedSplit
    X_train_val = pd.concat([X_train, X_val], axis=0)
    y_train_val = pd.concat([y_train, y_val], axis=0)

    # Create test_fold array: -1 for train, 0 for val
    test_fold = np.concatenate([
        np.full(len(X_train), -1),
        np.zeros(len(X_val))
    ])
    ps = PredefinedSplit(test_fold)

    # SVR Pipeline
    svr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto', 0.1, 1],
        'svr__kernel': ['rbf']
    }

    svr_grid = GridSearchCV(svr_pipeline, svr_param_grid, cv=ps, scoring='neg_root_mean_squared_error')
    svr_grid.fit(X_train_val, y_train_val)
    best_svr = svr_grid.best_estimator_

    # PLS Pipeline
    pls_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    pls_param_grid = {
        'pls__n_components': [1, 2, 3, 4, 5]
    }

    pls_grid = GridSearchCV(pls_pipeline, pls_param_grid, cv=ps, scoring='neg_root_mean_squared_error')
    # Filter n_components to be <= number of features
    valid_n_components = [n for n in pls_param_grid['pls__n_components'] if n <= len(features)]
    pls_grid.param_grid = {'pls__n_components': valid_n_components}

    pls_grid.fit(X_train_val, y_train_val)
    best_pls = pls_grid.best_estimator_

    # Test Predictions
    svr_preds = best_svr.predict(X_test)
    pls_preds = best_pls.predict(X_test).flatten()

    svr_rmse = root_mean_squared_error(y_test, svr_preds)
    pls_rmse = root_mean_squared_error(y_test, pls_preds)

    print(f"SVR Test RMSE: {svr_rmse:.4f}")
    print(f"PLS Test RMSE: {pls_rmse:.4f}")

    return svr_preds, pls_rmse, pls_preds, svr_rmse


import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def create_sequences(data, targets, seq_length):
    xs = []
    ys = []
    for i in range(len(data) - seq_length + 1):
        x = data[i:(i + seq_length)]
        y = targets[i + seq_length - 1]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

def train_evaluate_lstm(train_df, val_df, test_df, features, target_col):
    print("Training PyTorch LSTM model...")
    # Scaling
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    train_X_scaled = scaler_X.fit_transform(train_df[features])
    val_X_scaled = scaler_X.transform(val_df[features])
    test_X_scaled = scaler_X.transform(test_df[features])

    train_y_scaled = scaler_y.fit_transform(train_df[[target_col]]).flatten()
    val_y_scaled = scaler_y.transform(val_df[[target_col]]).flatten()
    test_y_scaled = scaler_y.transform(test_df[[target_col]]).flatten()

    # Hyperparameter Grid
    param_grid = {
        'hidden_size': [16, 32],
        'lr': [0.01, 0.001],
        'seq_length': [3, 5]
    }

    best_val_loss = float('inf')
    best_model_state = None
    best_params = None

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Grid Search
    for hidden_size in param_grid['hidden_size']:
        for lr in param_grid['lr']:
            for seq_length in param_grid['seq_length']:
                if len(train_X_scaled) < seq_length or len(val_X_scaled) < seq_length:
                    continue

                X_tr_seq, y_tr_seq = create_sequences(train_X_scaled, train_y_scaled, seq_length)
                X_va_seq, y_va_seq = create_sequences(val_X_scaled, val_y_scaled, seq_length)

                train_data = TensorDataset(torch.tensor(X_tr_seq, dtype=torch.float32), torch.tensor(y_tr_seq, dtype=torch.float32))
                val_data = TensorDataset(torch.tensor(X_va_seq, dtype=torch.float32), torch.tensor(y_va_seq, dtype=torch.float32))

                train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
                val_loader = DataLoader(val_data, batch_size=32, shuffle=False)

                model = LSTMModel(input_size=len(features), hidden_size=hidden_size).to(device)
                criterion = nn.MSELoss()
                optimizer = torch.optim.Adam(model.parameters(), lr=lr)

                # Train for max 50 epochs with simple early stopping
                epochs = 50
                patience = 10
                patience_counter = 0
                local_best_val_loss = float('inf')
                local_best_state = None

                for epoch in range(epochs):
                    model.train()
                    for batch_X, batch_y in train_loader:
                        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                        optimizer.zero_grad()
                        outputs = model(batch_X)
                        loss = criterion(outputs.view(-1), batch_y.view(-1))
                        loss.backward()
                        optimizer.step()

                    model.eval()
                    val_loss = 0
                    with torch.no_grad():
                        for batch_X, batch_y in val_loader:
                            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                            outputs = model(batch_X)
                            loss = criterion(outputs.view(-1), batch_y.view(-1))
                            val_loss += loss.item() * batch_X.size(0)
                    val_loss /= len(val_loader.dataset)

                    if val_loss < local_best_val_loss:
                        local_best_val_loss = val_loss
                        local_best_state = copy.deepcopy(model.state_dict())
                        patience_counter = 0
                    else:
                        patience_counter += 1

                    if patience_counter >= patience:
                        break

                if local_best_val_loss < best_val_loss:
                    best_val_loss = local_best_val_loss
                    best_model_state = local_best_state
                    best_params = {'hidden_size': hidden_size, 'lr': lr, 'seq_length': seq_length}

    # Evaluate best model on test set
    seq_length = best_params['seq_length']
    model = LSTMModel(input_size=len(features), hidden_size=best_params['hidden_size']).to(device)
    model.load_state_dict(best_model_state)
    model.eval()

    if len(test_X_scaled) < seq_length:
         # Edge case: test set is too small for the sequence length
         lstm_preds = np.full(len(test_X_scaled), np.nan)
         return lstm_preds, np.nan

    X_te_seq, y_te_seq = create_sequences(test_X_scaled, test_y_scaled, seq_length)
    test_tensor = torch.tensor(X_te_seq, dtype=torch.float32).to(device)

    with torch.no_grad():
        preds_scaled = model(test_tensor).cpu().numpy().flatten()

    preds = scaler_y.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()

    # Pad predictions to match the original test set length
    # The first (seq_length - 1) timestamps cannot be predicted
    pad_len = seq_length - 1
    lstm_preds = np.concatenate([np.full(pad_len, np.nan), preds])

    valid_lstm_idx = ~np.isnan(lstm_preds)
    lstm_rmse = root_mean_squared_error(test_df[target_col].values[valid_lstm_idx], lstm_preds[valid_lstm_idx])

    print(f"LSTM Test RMSE: {lstm_rmse:.4f}")

    return lstm_preds, lstm_rmse


def main():
    parser = argparse.ArgumentParser(description='Soft Sensing Machine Learning Pipeline')
    parser.add_argument('lab_data_file', type=str, help='Path to the laboratory data .xlsx file')
    parser.add_argument('rt_data_file', type=str, help='Path to the real-time data .xlsx file')
    parser.add_argument('-o', '--output', type=str, default='output_predictions.xlsx', help='Output .xlsx file path')

    args = parser.parse_args()

    # Load and align
    merged_df, lab_time_col, rt_time_col, rt_cols_to_check = load_and_align_data(args.lab_data_file, args.rt_data_file)
    print(f"Data aligned. Resulting rows: {len(merged_df)}")

    # Assume 'target' is the name of the column we want to predict, adjust if necessary
    # Let's auto-detect target as the last numeric column from the lab_df that isn't the time column
    lab_df_cols = pd.read_excel(args.lab_data_file).columns
    target_col = None
    for col in reversed(lab_df_cols):
         if col != lab_time_col and pd.api.types.is_numeric_dtype(merged_df[col]):
              target_col = col
              break

    if not target_col:
         print("Warning: Could not automatically detect a numeric target column from lab data. Defaulting to 'target'")
         target_col = 'target'

    print(f"Using '{target_col}' as the target variable.")

    # Split and feature select
    train_df, val_df, test_df, selected_features = split_and_select_features(merged_df, target_col)

    if len(selected_features) == 0:
        raise ValueError("No features selected (all correlations <= 0.1). Cannot train models.")

    # Train SVR and PLS
    svr_preds, pls_rmse, pls_preds, svr_rmse = train_evaluate_sklearn_models(train_df, val_df, test_df, selected_features, target_col)

    # Train LSTM
    lstm_preds, lstm_rmse = train_evaluate_lstm(train_df, val_df, test_df, selected_features, target_col)

    # Output results
    results_df = test_df.copy()
    results_df['SVR_Predictions'] = svr_preds
    results_df['PLS_Predictions'] = pls_preds
    results_df['LSTM_Predictions'] = lstm_preds

    # Write to Excel
    print(f"Writing test results and predictions to {args.output}...")
    with pd.ExcelWriter(args.output) as writer:
        results_df.to_excel(writer, sheet_name='Test Predictions', index=False)

        metrics_df = pd.DataFrame({
            'Model': ['SVR', 'PLS', 'LSTM'],
            'Test RMSE': [svr_rmse, pls_rmse, lstm_rmse]
        })
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print("Pipeline completed successfully.")

if __name__ == '__main__':
    main()
