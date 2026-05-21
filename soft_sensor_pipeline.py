import argparse
import pandas as pd
import numpy as np
import copy
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

def find_time_column(df):
    common_time_cols = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if col.lower() in common_time_cols:
            return col
    # Fallback: parsing first 10 rows
    for col in df.columns:
        if df[col].dtype in ['int64', 'float64']:
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except Exception:
            continue
    raise ValueError("Could not auto-detect a time column.")

def align_data(lab_df, rt_df):
    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df.dropna(subset=[lab_time_col], inplace=True)
    rt_df.dropna(subset=[rt_time_col], inplace=True)

    lab_df.sort_values(by=lab_time_col, inplace=True)
    rt_df.sort_values(by=rt_time_col, inplace=True)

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

    return merged_df, lab_time_col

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

def train_pytorch_lstm(X_train, y_train, X_val, y_val, X_test, seq_length_list, hidden_size_list, lr_list):
    best_loss = float('inf')
    best_model = None
    best_seq_length = seq_length_list[0]

    for seq_length in seq_length_list:
        if len(X_train) < seq_length or len(X_val) < seq_length:
            continue

        X_train_seq, y_train_seq = create_sequences(X_train, y_train, seq_length)
        X_val_seq, y_val_seq = create_sequences(X_val, y_val, seq_length)

        train_dataset = TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32), torch.tensor(y_train_seq, dtype=torch.float32))
        val_dataset = TensorDataset(torch.tensor(X_val_seq, dtype=torch.float32), torch.tensor(y_val_seq, dtype=torch.float32))

        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=False)
        val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

        for hidden_size in hidden_size_list:
            for lr in lr_list:
                model = LSTMModel(input_size=X_train.shape[1], hidden_size=hidden_size)
                criterion = nn.MSELoss()
                optimizer = torch.optim.Adam(model.parameters(), lr=lr)

                epochs = 100
                patience = 10
                best_val_loss = float('inf')
                epochs_no_improve = 0
                best_local_model = None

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

                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_local_model = copy.deepcopy(model)
                        epochs_no_improve = 0
                    else:
                        epochs_no_improve += 1

                    if epochs_no_improve >= patience:
                        break

                if best_val_loss < best_loss:
                    best_loss = best_val_loss
                    best_model = best_local_model
                    best_seq_length = seq_length

    if best_model is None:
        best_seq_length = seq_length_list[0]
        X_test_seq, _ = create_sequences(X_test, np.zeros(len(X_test)), best_seq_length)
        return np.full(len(X_test), np.nan)

    X_test_seq, _ = create_sequences(X_test, np.zeros(len(X_test)), best_seq_length)
    if len(X_test_seq) > 0:
        best_model.eval()
        with torch.no_grad():
            preds = best_model(torch.tensor(X_test_seq, dtype=torch.float32)).numpy().flatten()
    else:
        preds = np.array([])

    # Pad predictions to match original length
    padded_preds = np.full(len(X_test), np.nan)
    if len(preds) > 0:
        padded_preds[best_seq_length - 1:] = preds

    return padded_preds

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Pipeline")
    parser.add_argument('lab_data_file', help="Path to laboratory data Excel file")
    parser.add_argument('rt_data_file', help="Path to real-time data Excel file")
    parser.add_argument('-o', '--output', required=True, help="Path for output Excel file")
    args = parser.parse_args()

    # Load data
    lab_df = pd.read_excel(args.lab_data_file)
    rt_df = pd.read_excel(args.rt_data_file)

    # Align data
    aligned_df, time_col = align_data(lab_df, rt_df)

    # Drop lab_df non-numeric target variables if any exist
    # First column in lab_df except time is assumed to be target
    lab_cols = [c for c in lab_df.columns if c != time_col]
    target_col = lab_cols[0]

    # Chronological Split
    n_samples = len(aligned_df)
    train_end = int(n_samples * 0.7)
    val_end = int(n_samples * 0.85)

    train_df = aligned_df.iloc[:train_end]
    val_df = aligned_df.iloc[train_end:val_end]
    test_df = aligned_df.iloc[val_end:]

    # Feature Selection (Pearson Correlation > 0.1 on training data)
    numeric_train_df = train_df.select_dtypes(include=[np.number])
    if target_col not in numeric_train_df.columns:
        raise ValueError(f"Target column '{target_col}' must be numeric.")

    correlations = numeric_train_df.corr()[target_col].abs()
    selected_features = correlations[correlations > 0.1].index.tolist()
    selected_features.remove(target_col)

    if not selected_features:
        raise ValueError("No features selected with correlation > 0.1")

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    # Predefined Split for GridSearchCV
    test_fold = [-1] * len(X_train) + [0] * len(X_val)
    ps = PredefinedSplit(test_fold)

    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))

    # Fallback to standard CV if val set is empty
    cv = ps if len(X_val) > 0 else 3

    # --- SVR ---
    svr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto', 0.1, 1]
    }
    svr_grid = GridSearchCV(svr_pipeline, svr_param_grid, cv=cv, scoring='neg_mean_squared_error')
    svr_grid.fit(X_train_val, y_train_val)
    svr_preds = svr_grid.predict(X_test)

    # --- PLS ---
    pls_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    max_components = min(X_train.shape[1], X_train.shape[0])
    pls_param_grid = {
        'pls__n_components': range(1, max_components + 1)
    }
    pls_grid = GridSearchCV(pls_pipeline, pls_param_grid, cv=cv, scoring='neg_mean_squared_error')
    pls_grid.fit(X_train_val, y_train_val)
    pls_preds = pls_grid.predict(X_test).flatten()

    # --- PyTorch LSTM ---
    # Need to scale data manually for LSTM
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    seq_length_list = [2, 3, 5]
    hidden_size_list = [16, 32, 64]
    lr_list = [0.01, 0.001]

    lstm_preds = train_pytorch_lstm(
        X_train_scaled, y_train,
        X_val_scaled, y_val,
        X_test_scaled,
        seq_length_list, hidden_size_list, lr_list
    )

    # --- Metrics ---
    metrics = []

    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5
    metrics.append({'Model': 'SVR', 'Test_RMSE': svr_rmse})

    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5
    metrics.append({'Model': 'PLS', 'Test_RMSE': pls_rmse})

    valid_lstm_idx = ~np.isnan(lstm_preds)
    if valid_lstm_idx.sum() > 0:
        lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        lstm_rmse = np.nan
    metrics.append({'Model': 'LSTM', 'Test_RMSE': lstm_rmse})

    metrics_df = pd.DataFrame(metrics)

    # --- Predictions Sheet ---
    preds_df = test_df[[time_col, target_col]].copy()
    preds_df['SVR_Pred'] = svr_preds
    preds_df['PLS_Pred'] = pls_preds
    preds_df['LSTM_Pred'] = lstm_preds

    # Save output
    with pd.ExcelWriter(args.output) as writer:
        preds_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Pipeline completed successfully. Output saved to {args.output}")

if __name__ == '__main__':
    main()
