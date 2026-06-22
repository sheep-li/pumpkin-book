import argparse
import pandas as pd
import numpy as np
import openpyxl
import torch
import torch.nn as nn
from sklearn.model_selection import PredefinedSplit, GridSearchCV
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline
import copy

def parse_args():
    parser = argparse.ArgumentParser(description="Soft Sensor Data Pipeline")
    parser.add_argument("lab_data", help="Path to laboratory data xlsx file")
    parser.add_argument("rt_data", help="Path to real-time data xlsx file")
    parser.add_argument("-o", "--output", default="output.xlsx", help="Path to output xlsx file")
    return parser.parse_args()

def align_data(lab_df, rt_df):
    def get_time_col(df):
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                return col
            if any(kw in col.lower() for kw in ['time', 'date', 'timestamp', '时间', '日期']):
                try:
                    df[col] = pd.to_datetime(df[col])
                    return col
                except:
                    pass
        raise ValueError("Could not find a valid time column.")

    lab_time_col = get_time_col(lab_df)
    rt_time_col = get_time_col(rt_df)

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(by=lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(by=rt_time_col)

    merged_df = pd.merge_asof(
        lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='backward', suffixes=('', '_rt')
    )

    rt_cols = [c for c in rt_df.columns if c != rt_time_col]
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols]

    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    target_col = None
    for col in lab_df.columns:
        if col != lab_time_col and pd.api.types.is_numeric_dtype(lab_df[col]):
            target_col = col
            break

    if not target_col:
         raise ValueError("No numeric target column found in lab data.")

    return merged_df, target_col, lab_time_col

def select_features(df, target_col, time_col, threshold=0.1):
    correlations = df.corr(numeric_only=True)[target_col].abs()
    features = correlations[correlations > threshold].index.tolist()
    if target_col in features:
        features.remove(target_col)
    if time_col in features:
        features.remove(time_col)
    return features

def split_data(df):
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    return train_df, val_df, test_df

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def create_sequences(data, target, seq_length):
    xs, ys = [], []
    for i in range(len(data) - seq_length + 1):
        x = data[i:(i + seq_length)]
        y = target[i + seq_length - 1]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

def train_lstm(X_train, y_train, X_val, y_val, X_test, y_test, seq_length=5, epochs=100, lr=0.01):
    if len(X_train) < seq_length or len(X_val) < seq_length or len(X_test) < seq_length:
        print("Warning: Data length is less than seq_length. Returning NaNs for LSTM.")
        return np.full(len(y_test), np.nan), np.nan

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val, seq_length)
    X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test, seq_length)

    X_train_t = torch.tensor(X_train_seq, dtype=torch.float32)
    y_train_t = torch.tensor(y_train_seq, dtype=torch.float32)
    X_val_t = torch.tensor(X_val_seq, dtype=torch.float32)
    y_val_t = torch.tensor(y_val_seq, dtype=torch.float32)
    X_test_t = torch.tensor(X_test_seq, dtype=torch.float32)

    model = LSTMModel(input_size=X_train.shape[1])
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float('inf')
    best_model = None
    patience = 10
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        out = model(X_train_t)
        loss = criterion(out.view(-1), y_train_t.view(-1))
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_out = model(X_val_t)
            val_loss = criterion(val_out.view(-1), y_val_t.view(-1))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model = copy.deepcopy(model)
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    best_model.eval()
    with torch.no_grad():
        test_preds = best_model(X_test_t).numpy().flatten()

    padded_preds = np.full(len(y_test), np.nan)
    padded_preds[seq_length - 1:] = test_preds

    valid_idx = ~np.isnan(padded_preds)
    if np.any(valid_idx):
        rmse = mean_squared_error(y_test[valid_idx], padded_preds[valid_idx]) ** 0.5
    else:
        rmse = np.nan

    return padded_preds, rmse

def main():
    args = parse_args()

    lab_df = pd.read_excel(args.lab_data)
    rt_df = pd.read_excel(args.rt_data)

    df, target_col, time_col = align_data(lab_df, rt_df)
    df = df.ffill().bfill()

    features = select_features(df, target_col, time_col)

    if not features:
        raise ValueError("No features selected based on correlation threshold.")

    train_df, val_df, test_df = split_data(df)

    X_train, y_train = train_df[features].values, train_df[target_col].values
    X_val, y_val = val_df[features].values, val_df[target_col].values
    X_test, y_test = test_df[features].values, test_df[target_col].values

    # PredefinedSplit for validation
    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))
    test_fold = np.concatenate([-1 * np.ones(len(X_train)), np.zeros(len(X_val))])
    ps = PredefinedSplit(test_fold)
    cv = ps if len(X_val) > 0 else 3

    # SVR
    svr_pipe = Pipeline([('scaler', StandardScaler()), ('svr', SVR())])
    svr_params = {'svr__C': [0.1, 1, 10], 'svr__gamma': ['scale', 'auto']}
    svr_grid = GridSearchCV(svr_pipe, svr_params, cv=cv, scoring='neg_mean_squared_error')
    svr_grid.fit(X_train_val, y_train_val)
    svr_preds = svr_grid.predict(X_test)
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5

    # PLS
    pls_pipe = Pipeline([('scaler', StandardScaler()), ('pls', PLSRegression())])
    max_components = min(X_train_val.shape[1], X_train_val.shape[0])
    pls_params = {'pls__n_components': range(1, min(max_components, 10) + 1)}
    pls_grid = GridSearchCV(pls_pipe, pls_params, cv=cv, scoring='neg_mean_squared_error')
    pls_grid.fit(X_train_val, y_train_val)
    pls_preds = pls_grid.predict(X_test).flatten()
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    # LSTM
    lstm_preds, lstm_rmse = train_lstm(X_train, y_train, X_val, y_val, X_test, y_test)

    # Output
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

    with pd.ExcelWriter(args.output) as writer:
        predictions_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Results saved to {args.output}")

if __name__ == "__main__":
    main()
