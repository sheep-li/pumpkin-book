import argparse
import pandas as pd
import numpy as np
import copy
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.pipeline import Pipeline
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import warnings
warnings.filterwarnings('ignore')

def detect_time_col(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
    common_headers = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if any(h in str(col).lower() for h in common_headers):
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except:
                pass
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            df[col] = pd.to_datetime(df[col])
            return col
        except:
            pass
    raise ValueError("Could not detect time column.")

def align_data(lab_df, rt_df):
    lab_time_col = detect_time_col(lab_df)
    rt_time_col = detect_time_col(rt_df)

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(rt_time_col)

    merged_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='backward', suffixes=('', '_rt'))

    # Drop rows where real-time data is missing entirely due to merge_asof
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]

    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')
    return merged_df, lab_time_col

def perform_feature_selection(df, target_col, time_col):
    numeric_df = df.select_dtypes(include=[np.number])
    correlations = numeric_df.corrwith(df[target_col]).abs()

    # Select features with correlation > 0.1, drop target and time
    features = correlations[correlations > 0.1].index.tolist()
    if target_col in features:
        features.remove(target_col)
    if time_col in features:
        features.remove(time_col)
    return features

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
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

def train_lstm(X_train, y_train, X_val, y_val, seq_length=5):
    if len(X_train) < seq_length:
        seq_length = 1

    X_train_seq, y_train_seq = create_sequences(X_train, y_train, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val, y_val, seq_length)

    if len(X_train_seq) == 0: # not enough data
        X_train_seq, y_train_seq = X_train[:, np.newaxis, :], y_train
        X_val_seq, y_val_seq = X_val[:, np.newaxis, :], y_val
        seq_length = 1

    train_dataset = TensorDataset(torch.Tensor(X_train_seq), torch.Tensor(y_train_seq))
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    input_size = X_train.shape[1]
    model = LSTMModel(input_size, hidden_size=64, num_layers=2, output_size=1)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    best_loss = float('inf')
    best_model = None
    patience = 10
    patience_counter = 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    X_val_seq_tensor = torch.Tensor(X_val_seq).to(device)
    y_val_seq_tensor = torch.Tensor(y_val_seq).to(device)

    for epoch in range(100):
        model.train()
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs.view(-1), batch_y.view(-1))
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_seq_tensor)
            if len(val_outputs) > 0:
                val_loss = criterion(val_outputs.view(-1), y_val_seq_tensor.view(-1)).item()
            else:
                val_loss = float('inf')

        if val_loss < best_loss:
            best_loss = val_loss
            best_model = copy.deepcopy(model)
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    if best_model is None:
        best_model = model
    return best_model, seq_length

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('lab_data_file', help="Laboratory data Excel file")
    parser.add_argument('rt_data_file', help="Real-time data Excel file")
    parser.add_argument('-o', '--output', required=True, help="Output Excel file")
    args = parser.parse_args()

    # 1. Read files
    lab_df = pd.read_excel(args.lab_data_file)
    rt_df = pd.read_excel(args.rt_data_file)

    # 2. Align data
    merged_df, time_col = align_data(lab_df, rt_df)

    # 3. Handle missing values
    merged_df = merged_df.ffill().bfill()

    # Identify target col: first numeric col in lab_df excluding time_col
    target_col = None
    for col in lab_df.columns:
        if col != time_col and pd.api.types.is_numeric_dtype(lab_df[col]):
            target_col = col
            break

    if target_col is None:
        raise ValueError("No numeric target column found in laboratory data.")

    # 4. Feature selection
    features = perform_feature_selection(merged_df, target_col, time_col)
    if not features:
        features = [c for c in merged_df.columns if pd.api.types.is_numeric_dtype(merged_df[c]) and c != target_col and c != time_col]

    if not features:
        raise ValueError("No features available for training.")

    X = merged_df[features].values
    y = merged_df[target_col].values
    times = merged_df[time_col].values

    # 5. Split data 70/15/15 chronologically
    n = len(merged_df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    time_test = times[val_end:]
    y_test_true = y_test

    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError("Insufficient data for splitting.")

    # Combine train and val for sklearn models, using PredefinedSplit
    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))
    test_fold = np.concatenate((-1 * np.ones(len(X_train)), np.zeros(len(X_val))))
    ps = PredefinedSplit(test_fold)

    # Determine fallback CV if validation set is too small
    cv_method = ps if len(X_val) > 1 else (3 if len(X_train_val) >= 3 else 2)

    # 6. SVR Optimization
    svr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__epsilon': [0.01, 0.1, 0.2],
        'svr__gamma': ['scale', 'auto']
    }
    svr_grid = GridSearchCV(svr_pipeline, svr_param_grid, cv=cv_method, scoring='neg_mean_squared_error')
    svr_grid.fit(X_train_val, y_train_val)
    svr_preds = svr_grid.predict(X_test)
    svr_rmse = mean_squared_error(y_test_true, svr_preds) ** 0.5

    # 7. PLS Optimization
    pls_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    max_comp = min(len(features), len(X_train_val))
    pls_param_grid = {
        'pls__n_components': range(1, max(2, max_comp + 1))
    }
    pls_grid = GridSearchCV(pls_pipeline, pls_param_grid, cv=cv_method, scoring='neg_mean_squared_error')
    try:
        pls_grid.fit(X_train_val, y_train_val)
        pls_preds = pls_grid.predict(X_test).flatten()
    except Exception as e:
        # Fallback if PLS fails
        pls = PLSRegression(n_components=1)
        pls.fit(X_train_val, y_train_val)
        pls_preds = pls.predict(X_test).flatten()

    pls_rmse = mean_squared_error(y_test_true, pls_preds) ** 0.5

    # 8. LSTM Optimization
    scaler = StandardScaler()
    X_train_val_scaled = scaler.fit_transform(X_train_val)
    X_train_scaled = scaler.transform(X_train)
    if len(X_val) > 0:
        X_val_scaled = scaler.transform(X_val)
    else:
        X_val_scaled = X_train_scaled # fallback if val is empty
        y_val = y_train

    X_test_scaled = scaler.transform(X_test)

    best_lstm, seq_length = train_lstm(X_train_scaled, y_train, X_val_scaled, y_val)

    if seq_length > 1:
        X_test_seq, _ = create_sequences(X_test_scaled, y_test, seq_length)
    else:
        X_test_seq = X_test_scaled[:, np.newaxis, :]

    best_lstm.eval()
    with torch.no_grad():
        if len(X_test_seq) > 0:
            lstm_preds_seq = best_lstm(torch.Tensor(X_test_seq).to(next(best_lstm.parameters()).device)).cpu().numpy().flatten()
        else:
            lstm_preds_seq = []

    lstm_preds = np.full(len(X_test), np.nan)
    if len(lstm_preds_seq) > 0:
        lstm_preds[seq_length - 1:] = lstm_preds_seq

    valid_lstm_idx = ~np.isnan(lstm_preds)
    if valid_lstm_idx.sum() > 0:
        lstm_rmse = mean_squared_error(y_test_true[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        lstm_rmse = np.nan

    # 9. Output to Excel
    pred_df = pd.DataFrame({
        'Timestamp': time_test,
        'True_Target': y_test_true,
        'SVR_Pred': svr_preds,
        'PLS_Pred': pls_preds,
        'LSTM_Pred': lstm_preds
    })

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output, engine='openpyxl') as writer:
        pred_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Pipeline complete. Results saved to {args.output}")

if __name__ == '__main__':
    main()
