import argparse
import copy
import pandas as pd
import numpy as np
import openpyxl
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

def find_time_column(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Try parsing string columns with names suggesting time
    for col in df.columns:
        col_str = str(col).lower()
        if any(keyword in col_str for keyword in ['time', 'date', 'timestamp', '时间', '日期']):
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except (ValueError, TypeError):
                continue

    # Fallback: check first 10 rows
    for col in df.select_dtypes(include=['object', 'string']).columns:
        try:
            pd.to_datetime(df[col].head(10))
            df[col] = pd.to_datetime(df[col])
            return col
        except (ValueError, TypeError):
            continue

    raise ValueError("Could not automatically detect a time column in the dataset.")

class EarlyStopping:
    def __init__(self, patience=10, verbose=False, delta=0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta
        self.best_model_wts = None

    def __call__(self, val_loss, model):
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        self.val_loss_min = val_loss
        self.best_model_wts = copy.deepcopy(model.state_dict())

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def create_sequences(X, y, seq_length):
    xs = []
    ys = []
    for i in range(len(X) - seq_length + 1):
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length - 1])
    return np.array(xs), np.array(ys)

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Pipeline")
    parser.add_argument("lab_data", help="Path to laboratory data file (.xlsx)")
    parser.add_argument("rt_data", help="Path to real-time data file (.xlsx)")
    parser.add_argument("-o", "--output", required=True, help="Output file path (.xlsx)")
    args = parser.parse_args()

    # Load data
    lab_df = pd.read_excel(args.lab_data)
    rt_df = pd.read_excel(args.rt_data)

    # Detect time columns
    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    # Identify target variable (first numeric column excluding time)
    numeric_cols = lab_df.select_dtypes(include=[np.number]).columns
    numeric_cols = [col for col in numeric_cols if col != lab_time_col]
    if not numeric_cols:
        raise ValueError("No numeric target variable found in laboratory data.")
    target_var = numeric_cols[0]

    # Preprocess and sort
    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(rt_time_col)

    # Check if empty
    if lab_df.empty or rt_df.empty:
        raise ValueError("DataFrames are empty after dropping NaT in time columns.")

    # Align data
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Drop rows without matched real-time data
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]
    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    if merged_df.empty:
        raise ValueError("No matching records found between laboratory and real-time data.")

    merged_df = merged_df.ffill().bfill()
    merged_df = merged_df.dropna()

    if merged_df.empty:
         raise ValueError("DataFrames are empty after forward/backward filling and dropping NAs.")

    # Feature Selection (Pearson correlation)
    features = [col for col in merged_df.columns if col not in [lab_time_col, rt_time_col, target_var]]
    features = [col for col in features if pd.api.types.is_numeric_dtype(merged_df[col])]

    correlations = {}
    for feature in features:
        if merged_df[feature].nunique() > 1: # avoid constant columns
            corr = merged_df[target_var].corr(merged_df[feature])
            if not np.isnan(corr):
                correlations[feature] = abs(corr)

    # Select top features
    selected_features = sorted(correlations, key=correlations.get, reverse=True)[:max(1, len(correlations))]

    if not selected_features:
        raise ValueError("No valid features found after correlation analysis.")

    X = merged_df[selected_features].values
    y = merged_df[target_var].values
    time_index = merged_df[lab_time_col].values

    # Sequential split: 70% train, 15% validation, 15% test
    n = len(merged_df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]
    test_time = time_index[val_end:]

    if len(X_train) == 0 or len(X_val) == 0 or len(X_test) == 0:
        raise ValueError(f"Insufficient data to split into train/val/test. Total samples: {n}")

    # Prepare PredefinedSplit for validation optimization
    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))
    test_fold = np.concatenate([-1 * np.ones(len(X_train)), np.zeros(len(X_val))])
    ps = PredefinedSplit(test_fold)

    # Models definition
    models_preds = {}
    metrics = {}

    # SVR Optimization
    svr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto', 0.1, 0.01],
        'svr__epsilon': [0.1, 0.01, 0.001]
    }

    # Use standard CV if predefined split is problematic or too small
    cv = ps if len(X_val) > 1 else 3

    svr_grid = GridSearchCV(svr_pipeline, svr_param_grid, cv=cv, scoring='neg_root_mean_squared_error')
    svr_grid.fit(X_train_val, y_train_val)
    svr_preds = svr_grid.predict(X_test)
    models_preds['SVR_Pred'] = svr_preds
    metrics['SVR'] = mean_squared_error(y_test, svr_preds) ** 0.5

    # PLS Optimization
    pls_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    max_components = min(X_train_val.shape[1], X_train_val.shape[0])
    pls_param_grid = {
        'pls__n_components': list(range(1, max_components + 1))
    }
    pls_grid = GridSearchCV(pls_pipeline, pls_param_grid, cv=cv, scoring='neg_root_mean_squared_error')
    pls_grid.fit(X_train_val, y_train_val)
    pls_preds = pls_grid.predict(X_test).flatten()
    models_preds['PLS_Pred'] = pls_preds
    metrics['PLS'] = mean_squared_error(y_test, pls_preds) ** 0.5

    # LSTM Setup
    seq_length = min(5, len(X_train) - 1) if len(X_train) > 5 else 1

    if seq_length > 0:
        scaler_X = StandardScaler()
        scaler_y = StandardScaler()

        X_train_scaled = scaler_X.fit_transform(X_train)
        y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
        X_val_scaled = scaler_X.transform(X_val)
        y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1)).flatten()
        X_test_scaled = scaler_X.transform(X_test)

        X_seq_train, y_seq_train = create_sequences(X_train_scaled, y_train_scaled, seq_length)
        X_seq_val, y_seq_val = create_sequences(X_val_scaled, y_val_scaled, seq_length)
        X_seq_test, _ = create_sequences(X_test_scaled, y_test, seq_length) # we just need X

        # We need to account for cases where validation is too small for sequences
        if len(X_seq_val) == 0:
            X_seq_val, y_seq_val = X_seq_train[-1:], y_seq_train[-1:]

        # PyTorch Tensors
        train_dataset = TensorDataset(torch.tensor(X_seq_train, dtype=torch.float32), torch.tensor(y_seq_train, dtype=torch.float32))
        val_dataset = TensorDataset(torch.tensor(X_seq_val, dtype=torch.float32), torch.tensor(y_seq_val, dtype=torch.float32))

        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        lstm_model = LSTMModel(input_size=len(selected_features)).to(device)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(lstm_model.parameters(), lr=0.01)
        early_stopping = EarlyStopping(patience=10, verbose=False)

        num_epochs = 100
        for epoch in range(num_epochs):
            lstm_model.train()
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                optimizer.zero_grad()
                outputs = lstm_model(batch_X)
                loss = criterion(outputs.view(-1), batch_y.view(-1))
                loss.backward()
                optimizer.step()

            lstm_model.eval()
            val_loss = 0
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                    outputs = lstm_model(batch_X)
                    loss = criterion(outputs.view(-1), batch_y.view(-1))
                    val_loss += loss.item()
            val_loss /= len(val_loader)

            early_stopping(val_loss, lstm_model)
            if early_stopping.early_stop:
                break

        # Load best model
        if early_stopping.best_model_wts is not None:
             lstm_model.load_state_dict(early_stopping.best_model_wts)

        # Test prediction
        lstm_model.eval()
        if len(X_seq_test) > 0:
            with torch.no_grad():
                test_tensor = torch.tensor(X_seq_test, dtype=torch.float32).to(device)
                lstm_preds_scaled = lstm_model(test_tensor).cpu().numpy()
                lstm_preds_unscaled = scaler_y.inverse_transform(lstm_preds_scaled).flatten()

            # Pad the missing first seq_length - 1 elements
            lstm_preds = np.full(len(y_test), np.nan)
            lstm_preds[seq_length - 1:] = lstm_preds_unscaled
        else:
            lstm_preds = np.full(len(y_test), np.nan)
    else:
        lstm_preds = np.full(len(y_test), np.nan)

    models_preds['LSTM_Pred'] = lstm_preds

    # Calculate LSTM Metric on valid predictions
    valid_lstm_idx = ~np.isnan(lstm_preds)
    if valid_lstm_idx.any():
        metrics['LSTM'] = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        metrics['LSTM'] = np.nan

    # Export to Excel
    pred_df = pd.DataFrame({
        'Timestamp': test_time,
        'True_Value': y_test,
        'SVR_Pred': models_preds['SVR_Pred'],
        'PLS_Pred': models_preds['PLS_Pred'],
        'LSTM_Pred': models_preds['LSTM_Pred']
    })

    metrics_df = pd.DataFrame([metrics])
    metrics_df.index = ['Test_RMSE']
    metrics_df = metrics_df.reset_index().rename(columns={'index': 'Metric'})

    with pd.ExcelWriter(args.output, engine='openpyxl') as writer:
        pred_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Soft sensing pipeline completed successfully. Results saved to {args.output}")

if __name__ == "__main__":
    main()
