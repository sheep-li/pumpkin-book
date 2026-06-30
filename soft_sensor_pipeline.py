import argparse
import pandas as pd
import numpy as np
import copy
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV, PredefinedSplit, KFold
from sklearn.pipeline import Pipeline
import torch
import torch.nn as nn
import torch.optim as optim

def detect_time_column(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    time_keywords = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if any(keyword in str(col).lower() for keyword in time_keywords):
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except:
                continue

    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except:
                continue
    return None

def load_and_align_data(lab_path, rt_path):
    lab_df = pd.read_excel(lab_path)
    rt_df = pd.read_excel(rt_path)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    if not lab_time_col or not rt_time_col:
        raise ValueError("Could not detect time column in one or both files.")

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(by=lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(by=rt_time_col)

    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Drop rows that couldn't be matched (all rt columns are NaN)
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]

    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')
    merged_df = merged_df.ffill().bfill()

    target_col = [c for c in lab_df.columns if c != lab_time_col and pd.api.types.is_numeric_dtype(lab_df[c])][0]

    return merged_df, lab_time_col, target_col, rt_cols_in_merged

def select_features(df, target_col, feature_cols, threshold=0.1):
    correlations = df[feature_cols].corrwith(df[target_col]).abs()
    selected_features = correlations[correlations >= threshold].index.tolist()
    if not selected_features:
        selected_features = feature_cols # fallback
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

def create_sequences(data, target, seq_length):
    xs = []
    ys = []
    for i in range(len(data) - seq_length + 1):
        x = data[i:(i + seq_length)]
        y = target[i + seq_length - 1]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

def train_lstm(X_train, y_train, X_val, y_val, seq_length=5):
    X_train_seq, y_train_seq = create_sequences(X_train, y_train, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val, y_val, seq_length)

    if len(X_train_seq) == 0 or len(X_val_seq) == 0:
        return None

    X_train_t = torch.tensor(X_train_seq, dtype=torch.float32)
    y_train_t = torch.tensor(y_train_seq, dtype=torch.float32)
    X_val_t = torch.tensor(X_val_seq, dtype=torch.float32)
    y_val_t = torch.tensor(y_val_seq, dtype=torch.float32)

    model = LSTMModel(input_size=X_train.shape[1], hidden_size=32)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    best_loss = float('inf')
    best_model = None
    patience = 10
    patience_counter = 0

    for epoch in range(100):
        model.train()
        optimizer.zero_grad()
        out = model(X_train_t)
        loss = criterion(out.view(-1), y_train_t.view(-1))
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_out = model(X_val_t)
            val_loss = criterion(val_out.view(-1), y_val_t.view(-1)).item()

        if val_loss < best_loss:
            best_loss = val_loss
            best_model = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            break

    if best_model is not None:
        model.load_state_dict(best_model)
    return model

def main():
    parser = argparse.ArgumentParser(description="Soft Sensor Pipeline")
    parser.add_argument("lab_data_file", help="Path to lab data excel file")
    parser.add_argument("rt_data_file", help="Path to real-time data excel file")
    parser.add_argument("-o", "--output", dest="output_file", required=True, help="Path to output excel file")

    args = parser.parse_args()

    df, time_col, target_col, feature_cols = load_and_align_data(args.lab_data_file, args.rt_data_file)

    selected_features = select_features(df, target_col, feature_cols)

    X = df[selected_features].values
    y = df[target_col].values
    time_series = df[time_col].values

    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    time_test = time_series[val_end:]

    test_results = pd.DataFrame({
        'Timestamp': time_test,
        'True_Target': y_test
    })

    # Sklearn models setup
    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))

    test_fold = np.concatenate([
        np.full(len(X_train), -1),
        np.full(len(X_val), 0)
    ])

    if len(X_val) > 0:
        cv = PredefinedSplit(test_fold)
    else:
        cv = KFold(n_splits=3)

    scaler = StandardScaler()
    X_train_val_scaled = scaler.fit_transform(X_train_val)
    X_test_scaled = scaler.transform(X_test)
    X_train_scaled = scaler.transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # SVR
    svr = SVR()
    svr_params = {'C': [0.1, 1, 10], 'gamma': ['scale', 'auto']}
    svr_grid = GridSearchCV(svr, svr_params, cv=cv, scoring='neg_mean_squared_error')
    svr_grid.fit(X_train_val_scaled, y_train_val)
    svr_preds = svr_grid.predict(X_test_scaled)
    test_results['SVR_Pred'] = svr_preds
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5

    # PLS
    max_components = min(X_train_val_scaled.shape[1], X_train_val_scaled.shape[0])
    pls = PLSRegression()
    pls_params = {'n_components': range(1, max_components + 1)}
    pls_grid = GridSearchCV(pls, pls_params, cv=cv, scoring='neg_mean_squared_error')
    pls_grid.fit(X_train_val_scaled, y_train_val)
    pls_preds = pls_grid.predict(X_test_scaled).flatten()
    test_results['PLS_Pred'] = pls_preds
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    # LSTM
    seq_length = 5
    lstm_model = train_lstm(X_train_scaled, y_train, X_val_scaled, y_val, seq_length)
    if lstm_model:
        X_test_seq, _ = create_sequences(X_test_scaled, y_test, seq_length)
        if len(X_test_seq) > 0:
            lstm_model.eval()
            with torch.no_grad():
                lstm_preds_raw = lstm_model(torch.tensor(X_test_seq, dtype=torch.float32)).numpy().flatten()
            lstm_preds = np.concatenate([np.full(seq_length - 1, np.nan), lstm_preds_raw])
        else:
            lstm_preds = np.full(len(y_test), np.nan)
    else:
        lstm_preds = np.full(len(y_test), np.nan)

    test_results['LSTM_Pred'] = lstm_preds

    valid_lstm_idx = ~np.isnan(lstm_preds)
    if valid_lstm_idx.sum() > 0:
        lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        lstm_rmse = np.nan

    metrics = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output_file) as writer:
        test_results.to_excel(writer, sheet_name='Predictions', index=False)
        metrics.to_excel(writer, sheet_name='Metrics', index=False)

if __name__ == '__main__':
    main()
