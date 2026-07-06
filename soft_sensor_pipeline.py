import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV, PredefinedSplit
import warnings

warnings.filterwarnings('ignore')

def detect_time_col(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if any(name in str(col).lower() for name in common_names):
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except Exception:
                pass

    # Try parsing first 10 rows
    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                pd.to_datetime(df[col].head(10))
                df[col] = pd.to_datetime(df[col])
                return col
            except Exception:
                pass
    raise ValueError("Could not detect time column")

def align_data(lab_df, rt_df):
    lab_time_col = detect_time_col(lab_df)
    rt_time_col = detect_time_col(rt_df)

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(rt_time_col)

    # Align data
    merged = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='backward', suffixes=('', '_rt'))

    # Drop unmatched rows
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]
    merged = merged.dropna(subset=rt_cols_in_merged, how='all')

    # Forward/backward fill for remaining NAs if any
    merged = merged.ffill().bfill()

    return merged, lab_time_col

def feature_selection(df, target_col, features, threshold=0.1):
    corrs = df[features].corrwith(df[target_col]).abs()
    selected_features = corrs[corrs > threshold].index.tolist()
    if not selected_features:
        selected_features = features # Fallback if none are selected
    return selected_features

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

def train_lstm(X_train, y_train, X_val, y_val, seq_length=5, epochs=50, lr=0.01):
    X_train_seq, y_train_seq = create_sequences(X_train, y_train, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val, y_val, seq_length)

    train_dataset = TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32), torch.tensor(y_train_seq, dtype=torch.float32))
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=False)

    model = LSTMModel(input_size=X_train.shape[1], hidden_size=32)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_loss = np.inf
    best_model = None

    for epoch in range(epochs):
        model.train()
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs.view(-1), batch_y.view(-1))
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_outputs = model(torch.tensor(X_val_seq, dtype=torch.float32))
            val_loss = criterion(val_outputs.view(-1), torch.tensor(y_val_seq, dtype=torch.float32).view(-1)).item()

            if val_loss < best_loss:
                best_loss = val_loss
                best_model = model.state_dict()

    model.load_state_dict(best_model)
    return model

def main():
    parser = argparse.ArgumentParser(description="Soft Sensor Pipeline")
    parser.add_argument("lab_data_file", help="Path to laboratory data file (.xlsx)")
    parser.add_argument("rt_data_file", help="Path to real-time data file (.xlsx)")
    parser.add_argument("-o", "--output_file", default="output.xlsx", help="Output file path (.xlsx)")
    args = parser.parse_args()

    print("Loading data...")
    lab_df = pd.read_excel(args.lab_data_file)
    rt_df = pd.read_excel(args.rt_data_file)

    print("Aligning data...")
    merged, time_col = align_data(lab_df, rt_df)

    lab_cols_original = [c for c in lab_df.columns if c != detect_time_col(lab_df)]
    numeric_lab_cols = lab_df[lab_cols_original].select_dtypes(include=[np.number]).columns.tolist()

    if not numeric_lab_cols:
        raise ValueError("No numeric columns found in lab data to act as target.")
    target_col = numeric_lab_cols[0]

    rt_time_col_original = detect_time_col(rt_df)
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col_original]
    features = [c + '_rt' if c in lab_df.columns and c != detect_time_col(lab_df) else c for c in rt_cols_to_check]
    features = [f for f in features if f in merged.columns and pd.api.types.is_numeric_dtype(merged[f])]

    print(f"Target column: {target_col}")
    print("Selecting features...")
    selected_features = feature_selection(merged, target_col, features)
    print(f"Selected {len(selected_features)} features.")

    n_samples = len(merged)
    train_end = int(n_samples * 0.7)
    val_end = int(n_samples * 0.85)

    train_df = merged.iloc[:train_end]
    val_df = merged.iloc[train_end:val_end]
    test_df = merged.iloc[val_end:]

    X_train, y_train = train_df[selected_features].values, train_df[target_col].values
    X_val, y_val = val_df[selected_features].values, val_df[target_col].values
    X_test, y_test = test_df[selected_features].values, test_df[target_col].values

    scaler_X = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_val_scaled = scaler_X.transform(X_val)
    X_test_scaled = scaler_X.transform(X_test)

    scaler_y = StandardScaler()
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
    y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1)).flatten()

    X_train_val = np.vstack((X_train_scaled, X_val_scaled))
    y_train_val = np.hstack((y_train_scaled, y_val_scaled))
    test_fold = np.concatenate([np.full(len(X_train_scaled), -1), np.zeros(len(X_val_scaled))])
    ps = PredefinedSplit(test_fold)

    if len(X_val_scaled) == 0:
        cv_strategy = 3
    else:
        cv_strategy = ps

    print("Training SVR...")
    svr_params = {'C': [0.1, 1, 10], 'epsilon': [0.01, 0.1, 0.2]}
    svr_grid = GridSearchCV(SVR(), svr_params, cv=cv_strategy, scoring='neg_mean_squared_error')
    svr_grid.fit(X_train_val, y_train_val)
    svr_best = svr_grid.best_estimator_
    svr_preds_scaled = svr_best.predict(X_test_scaled)
    svr_preds = scaler_y.inverse_transform(svr_preds_scaled.reshape(-1, 1)).flatten()

    print("Training PLS...")
    max_components = min(len(selected_features), len(X_train_scaled))
    pls_params = {'n_components': range(1, max_components + 1)}
    pls_grid = GridSearchCV(PLSRegression(), pls_params, cv=cv_strategy, scoring='neg_mean_squared_error')
    pls_grid.fit(X_train_val, y_train_val)
    pls_best = pls_grid.best_estimator_
    pls_preds_scaled = pls_best.predict(X_test_scaled).flatten()
    pls_preds = scaler_y.inverse_transform(pls_preds_scaled.reshape(-1, 1)).flatten()

    print("Training LSTM...")
    seq_length = min(5, len(X_train_scaled) - 1) if len(X_train_scaled) > 1 else 1
    if seq_length > 1:
        lstm_model = train_lstm(X_train_scaled, y_train_scaled, X_val_scaled, y_val_scaled, seq_length=seq_length)
        lstm_model.eval()
        X_test_seq, _ = create_sequences(X_test_scaled, y_test, seq_length)
        with torch.no_grad():
            if len(X_test_seq) > 0:
                lstm_preds_scaled = lstm_model(torch.tensor(X_test_seq, dtype=torch.float32)).numpy().flatten()
                lstm_preds_part = scaler_y.inverse_transform(lstm_preds_scaled.reshape(-1, 1)).flatten()
                lstm_preds = np.concatenate([np.full(seq_length - 1, np.nan), lstm_preds_part])
            else:
                lstm_preds = np.full(len(X_test_scaled), np.nan)
    else:
        lstm_preds = np.full(len(X_test_scaled), np.nan)

    print("Calculating metrics...")
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    valid_lstm_idx = ~np.isnan(lstm_preds)
    if np.any(valid_lstm_idx):
        lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        lstm_rmse = np.nan

    print("Writing output...")
    predictions_df = pd.DataFrame({
        'Timestamp': test_df[time_col].values,
        'True_Target': y_test,
        'SVR_Pred': svr_preds,
        'PLS_Pred': pls_preds,
        'LSTM_Pred': lstm_preds
    })

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output_file) as writer:
        predictions_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print("Pipeline completed successfully.")

if __name__ == "__main__":
    main()
