import argparse
import pandas as pd
import numpy as np
import copy
from sklearn.model_selection import PredefinedSplit, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

def detect_time_column(df):
    time_headers = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in time_headers:
            return col

    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except Exception:
            continue
    raise ValueError("Could not automatically detect time column.")

def load_and_align_data(lab_file, rt_file):
    lab_df = pd.read_excel(lab_file)
    rt_df = pd.read_excel(rt_file)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(rt_time_col)

    aligned_df = pd.merge_asof(
        lab_df, rt_df,
        left_on=lab_time_col, right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]
    if lab_time_col == rt_time_col:
        rt_cols_to_check = [c for c in rt_cols_to_check if c != rt_time_col]

    aligned_df = aligned_df.dropna(subset=rt_cols_to_check, how='all')

    return aligned_df

def split_data(df):
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    return train_df, val_df, test_df

def select_features(train_df, target_col):
    numeric_df = train_df.select_dtypes(include=[np.number])
    if target_col not in numeric_df.columns:
        raise ValueError("Target column is not numeric or not found in data.")

    correlations = numeric_df.corr()[target_col].abs()
    selected_features = correlations[correlations > 0.1].index.tolist()
    if target_col in selected_features:
        selected_features.remove(target_col)

    return selected_features

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Machine Learning Pipeline")
    parser.add_argument("lab_data_file", help="Path to the laboratory data .xlsx file")
    parser.add_argument("rt_data_file", help="Path to the real-time data .xlsx file")
    parser.add_argument("-o", "--output_file", default="output.xlsx", help="Path to the output .xlsx file")
    args = parser.parse_args()

    print("Loading and aligning data...")
    aligned_df = load_and_align_data(args.lab_data_file, args.rt_data_file)
    print(f"Data aligned successfully. Shape: {aligned_df.shape}")

    # Identify target column (assuming it's the last column in lab data, but let's take the first numeric from lab data)
    lab_df = pd.read_excel(args.lab_data_file)
    lab_time_col = detect_time_column(lab_df)
    numeric_lab_cols = [c for c in lab_df.columns if c != lab_time_col and pd.api.types.is_numeric_dtype(lab_df[c])]
    if not numeric_lab_cols:
        raise ValueError("No numeric target column found in laboratory data.")
    target_col = numeric_lab_cols[0]

    # Pre-process: forward fill and backward fill missing values
    aligned_df = aligned_df.ffill().bfill()

    print("Splitting data...")
    train_df, val_df, test_df = split_data(aligned_df)

    print(f"Selecting features based on training set correlation with target '{target_col}'...")
    selected_features = select_features(train_df, target_col)
    print(f"Selected {len(selected_features)} features.")

    if len(selected_features) == 0:
        raise ValueError("No features selected. All correlations were below 0.1.")

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    # PredefinedSplit for validation set tuning
    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))
    test_fold = np.concatenate([-1 * np.ones(len(X_train)), np.zeros(len(X_val))])
    ps = PredefinedSplit(test_fold)

    models_results = {}
    test_predictions = pd.DataFrame()
    test_predictions['True_Value'] = y_test

    # --- SVR ---
    print("Training SVR...")
    svr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto', 0.1, 0.01]
    }
    svr_grid = GridSearchCV(svr_pipeline, svr_param_grid, cv=ps, scoring='neg_mean_squared_error', n_jobs=-1)
    svr_grid.fit(X_train_val, y_train_val)

    svr_best = svr_grid.best_estimator_
    svr_preds = svr_best.predict(X_test)
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5
    models_results['SVR'] = svr_rmse
    test_predictions['SVR_Pred'] = svr_preds
    print(f"SVR Test RMSE: {svr_rmse:.4f}")

    # --- PLS ---
    print("Training PLS...")
    pls_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    max_components = min(len(selected_features), len(X_train))
    pls_param_grid = {
        'pls__n_components': range(1, max_components + 1)
    }
    pls_grid = GridSearchCV(pls_pipeline, pls_param_grid, cv=ps, scoring='neg_mean_squared_error', n_jobs=-1)
    pls_grid.fit(X_train_val, y_train_val)

    pls_best = pls_grid.best_estimator_
    pls_preds = pls_best.predict(X_test).flatten()
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5
    models_results['PLS'] = pls_rmse
    test_predictions['PLS_Pred'] = pls_preds
    print(f"PLS Test RMSE: {pls_rmse:.4f}")

    # --- LSTM (PyTorch) ---
    print("Training PyTorch LSTM...")
    class LSTMModel(nn.Module):
        def __init__(self, input_size, hidden_size, num_layers=1):
            super(LSTMModel, self).__init__()
            self.hidden_size = hidden_size
            self.num_layers = num_layers
            self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
            self.fc = nn.Linear(hidden_size, 1)

        def forward(self, x):
            h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
            c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
            out, _ = self.lstm(x, (h0, c0))
            out = self.fc(out[:, -1, :])
            return out

    def create_sequences(data, target, seq_length):
        xs = []
        ys = []
        for i in range(len(data) - seq_length + 1):
            x = data[i:(i + seq_length)]
            y = target[i + seq_length - 1]
            xs.append(x)
            ys.append(y)
        return np.array(xs), np.array(ys)

    lstm_scaler = StandardScaler()
    X_train_scaled = lstm_scaler.fit_transform(X_train)
    X_val_scaled = lstm_scaler.transform(X_val)
    X_test_scaled = lstm_scaler.transform(X_test)

    # Hyperparameter Grid for LSTM
    lstm_hidden_sizes = [16, 32]
    lstm_seq_lengths = [3, 5]
    lstm_lrs = [0.01, 0.001]

    best_lstm_val_loss = float('inf')
    best_lstm_params = {}
    best_lstm_model = None
    best_seq_length = 3

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    criterion = nn.MSELoss()

    for seq_len in lstm_seq_lengths:
        X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train, seq_len)
        X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val, seq_len)

        train_data = TensorDataset(torch.from_numpy(X_train_seq).float(), torch.from_numpy(y_train_seq).float())
        val_data = TensorDataset(torch.from_numpy(X_val_seq).float(), torch.from_numpy(y_val_seq).float())

        train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_data, batch_size=32, shuffle=False)

        for hidden_size in lstm_hidden_sizes:
            for lr in lstm_lrs:
                model = LSTMModel(input_size=len(selected_features), hidden_size=hidden_size).to(device)
                optimizer = optim.Adam(model.parameters(), lr=lr)

                epochs = 50
                patience = 10
                best_epoch_val_loss = float('inf')
                epochs_no_improve = 0
                best_epoch_model = None

                for epoch in range(epochs):
                    model.train()
                    for batch_x, batch_y in train_loader:
                        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                        optimizer.zero_grad()
                        outputs = model(batch_x)
                        loss = criterion(outputs.view(-1), batch_y.view(-1))
                        loss.backward()
                        optimizer.step()

                    model.eval()
                    val_loss = 0.0
                    with torch.no_grad():
                        for batch_x, batch_y in val_loader:
                            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                            outputs = model(batch_x)
                            loss = criterion(outputs.view(-1), batch_y.view(-1))
                            val_loss += loss.item() * batch_x.size(0)
                    val_loss /= len(val_loader.dataset)

                    if val_loss < best_epoch_val_loss:
                        best_epoch_val_loss = val_loss
                        best_epoch_model = copy.deepcopy(model.state_dict())
                        epochs_no_improve = 0
                    else:
                        epochs_no_improve += 1
                        if epochs_no_improve == patience:
                            break

                if best_epoch_val_loss < best_lstm_val_loss:
                    best_lstm_val_loss = best_epoch_val_loss
                    best_lstm_params = {'hidden_size': hidden_size, 'seq_length': seq_len, 'lr': lr}
                    best_lstm_model = LSTMModel(input_size=len(selected_features), hidden_size=hidden_size).to(device)
                    best_lstm_model.load_state_dict(best_epoch_model)
                    best_seq_length = seq_len

    print(f"Best LSTM Params: {best_lstm_params}")

    # LSTM Evaluation
    X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test, best_seq_length)
    test_data = TensorDataset(torch.from_numpy(X_test_seq).float(), torch.from_numpy(y_test_seq).float())
    test_loader = DataLoader(test_data, batch_size=32, shuffle=False)

    best_lstm_model.eval()
    lstm_preds_seq = []
    with torch.no_grad():
        for batch_x, _ in test_loader:
            batch_x = batch_x.to(device)
            outputs = best_lstm_model(batch_x)
            lstm_preds_seq.extend(outputs.view(-1).cpu().numpy())

    lstm_preds_seq = np.array(lstm_preds_seq)

    # Pad predictions with NaNs to match original test set length
    lstm_preds = np.full(len(y_test), np.nan)
    lstm_preds[best_seq_length - 1:] = lstm_preds_seq

    valid_lstm_idx = ~np.isnan(lstm_preds)
    if np.any(valid_lstm_idx):
        lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        lstm_rmse = np.nan

    models_results['LSTM'] = lstm_rmse
    test_predictions['LSTM_Pred'] = lstm_preds
    print(f"LSTM Test RMSE: {lstm_rmse:.4f}")

    # --- Output to Excel ---
    print(f"Saving results to {args.output_file}...")
    metrics_df = pd.DataFrame(list(models_results.items()), columns=['Model', 'Test_RMSE'])

    with pd.ExcelWriter(args.output_file) as writer:
        test_predictions.to_excel(writer, sheet_name='Test_Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Test_Metrics', index=False)

    print("Pipeline completed successfully.")

if __name__ == "__main__":
    main()
