import argparse
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.metrics import mean_squared_error
import warnings

warnings.filterwarnings('ignore')

def detect_time_col(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    time_keywords = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if any(kw in str(col).lower() for kw in time_keywords):
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except Exception:
                pass

    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            try:
                pd.to_datetime(df[col].head(10))
                df[col] = pd.to_datetime(df[col])
                return col
            except Exception:
                pass
    raise ValueError("Cannot detect time column in dataframe")

def align_data(lab_df, rt_df):
    lab_time_col = detect_time_col(lab_df)
    rt_time_col = detect_time_col(rt_df)

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(by=lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(by=rt_time_col)

    rt_cols_to_check = rt_df.columns.tolist()

    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]
    rt_cols_in_merged = [c for c in rt_cols_in_merged if c != rt_time_col and c != rt_time_col + '_rt']

    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')
    merged_df = merged_df.ffill().bfill()

    return merged_df, lab_time_col, rt_cols_in_merged

def select_variables(df, feature_cols, target_col, threshold=0.1):
    correlations = {}
    for col in feature_cols:
        corr = df[col].corr(df[target_col])
        if not np.isnan(corr) and np.abs(corr) >= threshold:
            correlations[col] = np.abs(corr)

    selected_features = sorted(correlations.keys(), key=lambda x: correlations[x], reverse=True)
    if not selected_features:
        selected_features = feature_cols
    return selected_features

def create_sequences(X, y, seq_length):
    xs = []
    ys = []
    for i in range(len(X) - seq_length + 1):
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length - 1])
    return np.array(xs), np.array(ys)

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def train_lstm(X_train, y_train, X_val, y_val, input_size, seq_length=5, epochs=100, lr=0.01):
    X_train_seq, y_train_seq = create_sequences(X_train, y_train, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val, y_val, seq_length)

    if len(X_train_seq) == 0:
        return None

    X_train_tensor = torch.tensor(X_train_seq, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train_seq, dtype=torch.float32)
    X_val_tensor = torch.tensor(X_val_seq, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val_seq, dtype=torch.float32)

    model = LSTMModel(input_size)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_loss = np.inf
    best_model_wts = copy.deepcopy(model.state_dict())
    patience = 10
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train_tensor)
        loss = criterion(outputs.view(-1), y_train_tensor.view(-1))
        loss.backward()
        optimizer.step()

        if len(X_val_seq) > 0:
            model.eval()
            with torch.no_grad():
                val_outputs = model(X_val_tensor)
                val_loss = criterion(val_outputs.view(-1), y_val_tensor.view(-1)).item()
            if val_loss < best_loss:
                best_loss = val_loss
                best_model_wts = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    break

    if len(X_val_seq) > 0:
        model.load_state_dict(best_model_wts)

    return model, seq_length

def main():
    parser = argparse.ArgumentParser(description="Soft Sensor Pipeline")
    parser.add_argument("lab_data", help="Laboratory data Excel file")
    parser.add_argument("rt_data", help="Real-time data Excel file")
    parser.add_argument("-o", "--output", required=True, help="Output Excel file")
    args = parser.parse_args()

    lab_df = pd.read_excel(args.lab_data)
    rt_df = pd.read_excel(args.rt_data)

    merged_df, time_col, feature_cols = align_data(lab_df, rt_df)

    lab_numeric_cols = [c for c in lab_df.columns if pd.api.types.is_numeric_dtype(lab_df[c]) and c != time_col]
    target_col = lab_numeric_cols[0]

    feature_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(merged_df[c])]
    selected_features = select_variables(merged_df, feature_cols, target_col)

    n_samples = len(merged_df)
    train_size = int(0.7 * n_samples)
    val_size = int(0.15 * n_samples)

    train_df = merged_df.iloc[:train_size]
    val_df = merged_df.iloc[train_size:train_size+val_size]
    test_df = merged_df.iloc[train_size+val_size:]

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train = scaler_X.fit_transform(train_df[selected_features])
    y_train = scaler_y.fit_transform(train_df[[target_col]]).flatten()

    X_val = scaler_X.transform(val_df[selected_features])
    y_val = scaler_y.transform(val_df[[target_col]]).flatten()

    X_test = scaler_X.transform(test_df[selected_features])
    y_test = scaler_y.transform(test_df[[target_col]]).flatten()

    # PredefinedSplit for GridSearch
    test_fold = np.concatenate([np.full(len(X_train), -1), np.zeros(len(X_val))])
    X_train_val = np.concatenate([X_train, X_val])
    y_train_val = np.concatenate([y_train, y_val])

    ps = PredefinedSplit(test_fold)
    if len(np.unique(test_fold)) < 2:
        cv = 3
    else:
        cv = ps

    # SVR
    svr_params = {'C': [0.1, 1, 10], 'gamma': ['scale', 'auto', 0.1, 1]}
    svr_grid = GridSearchCV(SVR(), svr_params, cv=cv, scoring='neg_mean_squared_error')
    svr_grid.fit(X_train_val, y_train_val)
    svr_best = svr_grid.best_estimator_
    svr_preds_scaled = svr_best.predict(X_test)
    svr_preds = scaler_y.inverse_transform(svr_preds_scaled.reshape(-1, 1)).flatten()

    # PLS
    max_comp = min(len(selected_features), len(X_train_val))
    pls_params = {'n_components': range(1, max_comp + 1)}
    pls_grid = GridSearchCV(PLSRegression(), pls_params, cv=cv, scoring='neg_mean_squared_error')
    pls_grid.fit(X_train_val, y_train_val)
    pls_best = pls_grid.best_estimator_
    pls_preds_scaled = pls_best.predict(X_test).flatten()
    pls_preds = scaler_y.inverse_transform(pls_preds_scaled.reshape(-1, 1)).flatten()

    # LSTM
    seq_length = 3
    lstm_model, seq_len = train_lstm(X_train, y_train, X_val, y_val, input_size=len(selected_features), seq_length=seq_length)

    if lstm_model is not None and len(X_test) >= seq_length:
        X_test_seq, _ = create_sequences(X_test, y_test, seq_length)
        X_test_tensor = torch.tensor(X_test_seq, dtype=torch.float32)
        lstm_model.eval()
        with torch.no_grad():
            lstm_preds_scaled = lstm_model(X_test_tensor).numpy().flatten()

        lstm_preds_scaled_pad = np.full(len(X_test), np.nan)
        lstm_preds_scaled_pad[seq_length - 1:] = lstm_preds_scaled

        valid_lstm_idx = ~np.isnan(lstm_preds_scaled_pad)
        lstm_preds = np.full(len(X_test), np.nan)
        if np.any(valid_lstm_idx):
            lstm_preds[valid_lstm_idx] = scaler_y.inverse_transform(
                lstm_preds_scaled_pad[valid_lstm_idx].reshape(-1, 1)
            ).flatten()
    else:
        lstm_preds = np.full(len(X_test), np.nan)

    y_test_inv = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()

    results_df = pd.DataFrame({
        'Timestamp': test_df[time_col].values,
        target_col: y_test_inv,
        'SVR_Pred': svr_preds,
        'PLS_Pred': pls_preds,
        'LSTM_Pred': lstm_preds
    })

    svr_rmse = mean_squared_error(y_test_inv, svr_preds) ** 0.5
    pls_rmse = mean_squared_error(y_test_inv, pls_preds) ** 0.5

    valid_lstm_idx = ~np.isnan(lstm_preds)
    if np.any(valid_lstm_idx):
        lstm_rmse = mean_squared_error(y_test_inv[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        lstm_rmse = np.nan

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output) as writer:
        results_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

if __name__ == '__main__':
    main()
