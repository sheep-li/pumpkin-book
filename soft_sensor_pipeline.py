import argparse
import pandas as pd
import numpy as np
import copy
import warnings
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.metrics import mean_squared_error

warnings.filterwarnings('ignore')

def detect_time_column(df):
    common_headers = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in common_headers:
            return col

    # Try parsing first 10 rows
    for col in df.select_dtypes(exclude=[np.number]).columns:
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except:
            continue
    raise ValueError("Could not detect time column.")

def align_data(lab_file, rt_file):
    print(f"Loading data from {lab_file} and {rt_file}...")
    lab_df = pd.read_excel(lab_file)
    rt_df = pd.read_excel(rt_file)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    print(f"Detected lab time column: {lab_time_col}")
    print(f"Detected rt time column: {rt_time_col}")

    # Convert to datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Drop NaT in time column
    lab_df.dropna(subset=[lab_time_col], inplace=True)
    rt_df.dropna(subset=[rt_time_col], inplace=True)

    # Sort by time column
    lab_df.sort_values(by=lab_time_col, inplace=True)
    rt_df.sort_values(by=rt_time_col, inplace=True)

    print("Aligning data using pandas.merge_asof...")
    # Merge
    merged_df = pd.merge_asof(
        lab_df, rt_df,
        left_on=lab_time_col, right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    rt_cols = [c for c in rt_df.columns if c != rt_time_col]
    rt_cols_to_check = []
    for c in rt_cols:
        if c in lab_df.columns:
            rt_cols_to_check.append(c + '_rt')
        else:
            rt_cols_to_check.append(c)

    if len(rt_cols_to_check) > 0:
        merged_df.dropna(subset=rt_cols_to_check, how='all', inplace=True)

    return merged_df, lab_time_col

def main():
    parser = argparse.ArgumentParser(description="Soft Sensor Pipeline")
    parser.add_argument("lab_data_file", help="Path to laboratory data file (xlsx)")
    parser.add_argument("rt_data_file", help="Path to real-time data file (xlsx)")
    parser.add_argument("-o", "--output", default="output.xlsx", help="Path to output file (xlsx)")
    args = parser.parse_args()

    merged_df, time_col = align_data(args.lab_data_file, args.rt_data_file)
    print(f"Data alignment complete. Merged shape: {merged_df.shape}")

    # Determine the target variable
    lab_cols = [c for c in pd.read_excel(args.lab_data_file).columns if c != time_col]
    if len(lab_cols) == 0:
        raise ValueError("No target variables found in laboratory data.")
    target_var = lab_cols[0] # Assume the first non-time column is the target
    print(f"Target variable determined as: {target_var}")

    # 2. Data Splitting
    print("Splitting data into 70% train, 15% validation, 15% test...")
    n = len(merged_df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = merged_df.iloc[:train_end].copy()
    val_df = merged_df.iloc[train_end:val_end].copy()
    test_df = merged_df.iloc[val_end:].copy()

    # 1. Feature Selection (on train data only to avoid leakage)
    print("Performing feature selection using Pearson correlation...")
    numeric_train = train_df.select_dtypes(include=[np.number])
    if target_var not in numeric_train.columns:
         raise ValueError(f"Target variable {target_var} is not numeric.")

    correlations = numeric_train.corr()[target_var].drop(target_var)
    selected_features = correlations[correlations.abs() > 0.1].index.tolist()
    print(f"Selected {len(selected_features)} features based on correlation > 0.1.")

    if len(selected_features) == 0:
        print("Warning: No features selected with correlation > 0.1. Falling back to all numeric features.")
        selected_features = [c for c in numeric_train.columns if c != target_var and c != time_col]

    # Prepare data arrays
    X_train = train_df[selected_features].values
    y_train = train_df[target_var].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_var].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_var].values

    # Prepare combined train+val sets for GridSearchCV with PredefinedSplit
    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))

    # -1 for train, 0 for validation
    test_fold = np.concatenate([-1 * np.ones(len(y_train)), np.zeros(len(y_val))])
    ps = PredefinedSplit(test_fold)

    # 3. Model Training (SVR, PLS)
    print("Training SVR...")
    svr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto', 0.1, 0.01],
        'svr__epsilon': [0.01, 0.1, 0.2]
    }

    try:
        svr_grid = GridSearchCV(svr_pipeline, svr_param_grid, cv=ps, scoring='neg_root_mean_squared_error', n_jobs=-1)
        svr_grid.fit(X_train_val, y_train_val)
    except ValueError:
        print("Predefined split failed for SVR, falling back to 3-fold CV...")
        svr_grid = GridSearchCV(svr_pipeline, svr_param_grid, cv=3, scoring='neg_root_mean_squared_error', n_jobs=-1)
        svr_grid.fit(X_train_val, y_train_val)

    best_svr = svr_grid.best_estimator_
    svr_preds = best_svr.predict(X_test)
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5
    print(f"SVR best params: {svr_grid.best_params_}, Test RMSE: {svr_rmse:.4f}")

    print("Training PLS...")
    pls_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    max_components = min(X_train.shape[1], X_train.shape[0])
    pls_param_grid = {
        'pls__n_components': range(1, max_components + 1)
    }

    try:
        pls_grid = GridSearchCV(pls_pipeline, pls_param_grid, cv=ps, scoring='neg_root_mean_squared_error', n_jobs=-1)
        pls_grid.fit(X_train_val, y_train_val)
    except ValueError:
        print("Predefined split failed for PLS, falling back to 3-fold CV...")
        pls_grid = GridSearchCV(pls_pipeline, pls_param_grid, cv=3, scoring='neg_root_mean_squared_error', n_jobs=-1)
        pls_grid.fit(X_train_val, y_train_val)

    best_pls = pls_grid.best_estimator_
    pls_preds = best_pls.predict(X_test).flatten()
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5
    print(f"PLS best params: {pls_grid.best_params_}, Test RMSE: {pls_rmse:.4f}")

    # 4. Model Training (LSTM)
    print("Training PyTorch LSTM...")
    # Scale data for LSTM
    lstm_scaler = StandardScaler()
    X_train_scaled = lstm_scaler.fit_transform(X_train)
    X_val_scaled = lstm_scaler.transform(X_val)
    X_test_scaled = lstm_scaler.transform(X_test)

    def create_sequences(X, y, seq_length):
        xs, ys = [], []
        for i in range(len(X) - seq_length + 1):
            xs.append(X[i:(i + seq_length)])
            ys.append(y[i + seq_length - 1])
        return np.array(xs), np.array(ys)

    class SimpleLSTM(nn.Module):
        def __init__(self, input_size, hidden_size, num_layers=1):
            super(SimpleLSTM, self).__init__()
            self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
            self.fc = nn.Linear(hidden_size, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            out = self.fc(out[:, -1, :])
            return out

    # Simple manual grid search for LSTM
    lstm_param_grid = {
        'hidden_size': [16, 32],
        'seq_length': [3, 5],
        'lr': [0.01, 0.001]
    }

    best_lstm_model = None
    best_lstm_val_loss = float('inf')
    best_lstm_params = {}
    best_seq_length = 3

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} for LSTM")

    for hidden_size in lstm_param_grid['hidden_size']:
        for seq_length in lstm_param_grid['seq_length']:
            for lr in lstm_param_grid['lr']:
                if len(X_train_scaled) < seq_length or len(X_val_scaled) < seq_length:
                    continue

                X_seq_train, y_seq_train = create_sequences(X_train_scaled, y_train, seq_length)
                X_seq_val, y_seq_val = create_sequences(X_val_scaled, y_val, seq_length)

                train_dataset = TensorDataset(torch.tensor(X_seq_train, dtype=torch.float32), torch.tensor(y_seq_train, dtype=torch.float32))
                val_dataset = TensorDataset(torch.tensor(X_seq_val, dtype=torch.float32), torch.tensor(y_seq_val, dtype=torch.float32))

                train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
                val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

                model = SimpleLSTM(input_size=X_train_scaled.shape[1], hidden_size=hidden_size).to(device)
                criterion = nn.MSELoss()
                optimizer = torch.optim.Adam(model.parameters(), lr=lr)

                epochs = 50
                best_epoch_val_loss = float('inf')
                best_epoch_model = None
                patience = 5
                patience_counter = 0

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
                    val_loss /= len(val_dataset)

                    if val_loss < best_epoch_val_loss:
                        best_epoch_val_loss = val_loss
                        best_epoch_model = copy.deepcopy(model.state_dict())
                        patience_counter = 0
                    else:
                        patience_counter += 1

                    if patience_counter >= patience:
                        break

                if best_epoch_val_loss < best_lstm_val_loss:
                    best_lstm_val_loss = best_epoch_val_loss
                    best_lstm_params = {'hidden_size': hidden_size, 'seq_length': seq_length, 'lr': lr}
                    model.load_state_dict(best_epoch_model)
                    best_lstm_model = copy.deepcopy(model)
                    best_seq_length = seq_length

    print(f"LSTM best params: {best_lstm_params}")

    # Evaluate best LSTM
    lstm_preds_full = np.full(len(y_test), np.nan)
    if len(X_test_scaled) >= best_seq_length:
        X_seq_test, y_seq_test = create_sequences(X_test_scaled, y_test, best_seq_length)
        best_lstm_model.eval()
        with torch.no_grad():
            X_tensor = torch.tensor(X_seq_test, dtype=torch.float32).to(device)
            lstm_preds = best_lstm_model(X_tensor).cpu().numpy().flatten()

        lstm_preds_full[best_seq_length - 1:] = lstm_preds
        valid_lstm_idx = ~np.isnan(lstm_preds_full)
        lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds_full[valid_lstm_idx]) ** 0.5
        print(f"LSTM Test RMSE: {lstm_rmse:.4f}")
    else:
        lstm_rmse = np.nan
        print("Not enough test data to evaluate LSTM.")

    # 5. Evaluation & Output
    print(f"Saving results to {args.output}...")

    predictions_df = pd.DataFrame({
        'Timestamp': test_df[time_col].values,
        'True_Target': y_test,
        'SVR_Pred': svr_preds,
        'PLS_Pred': pls_preds,
        'LSTM_Pred': lstm_preds_full
    })

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output, engine='openpyxl') as writer:
        predictions_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print("Pipeline completed successfully.")

if __name__ == "__main__":
    main()
