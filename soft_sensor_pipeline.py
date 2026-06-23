import argparse
import pandas as pd
import numpy as np
import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import PredefinedSplit, GridSearchCV

def find_time_column(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    keywords = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if any(kw in str(col).lower() for kw in keywords):
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except Exception:
                pass

    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            df[col] = pd.to_datetime(df[col])
            return col
        except Exception:
            pass

    raise ValueError("Could not find a time column in the dataframe.")

def align_data(lab_df, rt_df):
    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(by=lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(by=rt_time_col)

    merged = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='backward', suffixes=('', '_rt'))

    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]

    merged = merged.dropna(subset=rt_cols_in_merged, how='all')
    return merged, lab_time_col

def feature_selection(df, target_col, time_col):
    numeric_df = df.select_dtypes(include=[np.number])
    if target_col not in numeric_df.columns:
        numeric_df[target_col] = pd.to_numeric(df[target_col], errors='coerce')
        numeric_df = numeric_df.dropna(subset=[target_col])

    correlations = numeric_df.corr()[target_col].drop(target_col, errors='ignore')
    selected_features = correlations[correlations.abs() > 0.1].index.tolist()
    if not selected_features:
        selected_features = correlations.abs().sort_values(ascending=False).head(5).index.tolist()
    return selected_features

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def create_sequences(X, y, seq_length):
    xs, ys = [], []
    for i in range(len(X) - seq_length + 1):
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length - 1])
    return np.array(xs), np.array(ys)

def main():
    parser = argparse.ArgumentParser(description="Soft Sensor Pipeline")
    parser.add_argument("lab_data_file", help="Path to laboratory data file (.xlsx)")
    parser.add_argument("rt_data_file", help="Path to real-time data file (.xlsx)")
    parser.add_argument("-o", "--output", dest="output_file", default="output.xlsx", help="Output file path (.xlsx)")
    args = parser.parse_args()

    lab_df = pd.read_excel(args.lab_data_file)
    rt_df = pd.read_excel(args.rt_data_file)

    merged_df, time_col = align_data(lab_df, rt_df)

    target_col = None
    for col in lab_df.columns:
        if col != time_col and pd.api.types.is_numeric_dtype(lab_df[col]):
            target_col = col
            break

    if target_col is None:
        raise ValueError("Could not find a numeric target column in laboratory data.")

    merged_df = merged_df.dropna(subset=[target_col])
    merged_df = merged_df.ffill().bfill()

    features = feature_selection(merged_df, target_col, time_col)
    features = [f for f in features if f != time_col and f != target_col and f in merged_df.columns]

    if not features:
        raise ValueError("No features selected for modeling.")

    n = len(merged_df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = merged_df.iloc[:train_end]
    val_df = merged_df.iloc[train_end:val_end]
    test_df = merged_df.iloc[val_end:]

    X_train, y_train = train_df[features].values, train_df[target_col].values
    X_val, y_val = val_df[features].values, val_df[target_col].values
    X_test, y_test = test_df[features].values, test_df[target_col].values

    test_timestamps = test_df[time_col].values

    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))
    test_fold = np.concatenate((np.full(len(X_train), -1), np.zeros(len(X_val))))
    ps = PredefinedSplit(test_fold)

    cv = ps if len(val_df) > 0 else 3

    # PLS
    max_comp = min(len(features), len(X_train_val))
    pls_params = {'pls__n_components': range(1, max_comp + 1)}
    pls_pipe = Pipeline([('scaler', StandardScaler()), ('pls', PLSRegression())])
    pls_grid = GridSearchCV(pls_pipe, pls_params, cv=cv, scoring='neg_mean_squared_error')
    pls_grid.fit(X_train_val, y_train_val)
    pls_best = pls_grid.best_estimator_
    pls_preds = pls_best.predict(X_test).flatten()
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    # SVR
    svr_params = {'svr__C': [0.1, 1, 10], 'svr__gamma': ['scale', 'auto']}
    svr_pipe = Pipeline([('scaler', StandardScaler()), ('svr', SVR())])
    svr_grid = GridSearchCV(svr_pipe, svr_params, cv=cv, scoring='neg_mean_squared_error')
    svr_grid.fit(X_train_val, y_train_val)
    svr_best = svr_grid.best_estimator_
    svr_preds = svr_best.predict(X_test).flatten()
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5

    # LSTM
    seq_length = min(5, len(train_df))
    if seq_length > 1 and len(X_train) >= seq_length:
        scaler_X = StandardScaler()
        scaler_y = StandardScaler()

        X_train_scaled = scaler_X.fit_transform(X_train)
        y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
        X_val_scaled = scaler_X.transform(X_val)
        y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1)).flatten()
        X_test_scaled = scaler_X.transform(X_test)

        X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train_scaled, seq_length)
        X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val_scaled, seq_length)
        X_test_seq, _ = create_sequences(X_test_scaled, np.zeros(len(X_test_scaled)), seq_length)

        train_loader = DataLoader(TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32),
                                                torch.tensor(y_train_seq, dtype=torch.float32)),
                                  batch_size=min(32, len(X_train_seq)), shuffle=True)

        model = LSTMModel(input_size=len(features))
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

        best_loss = float('inf')
        best_model = None
        patience = 10
        patience_counter = 0

        for epoch in range(100):
            model.train()
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs.view(-1), batch_y.view(-1))
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                if len(X_val_seq) > 0:
                    val_outputs = model(torch.tensor(X_val_seq, dtype=torch.float32))
                    val_loss = criterion(val_outputs.view(-1), torch.tensor(y_val_seq, dtype=torch.float32).view(-1)).item()
                else:
                    val_loss = loss.item() # fallback

            if val_loss < best_loss:
                best_loss = val_loss
                best_model = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    break

        model.load_state_dict(best_model)
        model.eval()
        with torch.no_grad():
            if len(X_test_seq) > 0:
                lstm_preds_scaled = model(torch.tensor(X_test_seq, dtype=torch.float32)).numpy()
                lstm_preds = scaler_y.inverse_transform(lstm_preds_scaled).flatten()
            else:
                lstm_preds = np.array([])

        lstm_preds_padded = np.full(len(X_test), np.nan)
        if len(lstm_preds) > 0:
            lstm_preds_padded[seq_length - 1:] = lstm_preds

        valid_lstm_idx = ~np.isnan(lstm_preds_padded)
        if valid_lstm_idx.sum() > 0:
            lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds_padded[valid_lstm_idx]) ** 0.5
        else:
            lstm_rmse = np.nan
    else:
        lstm_preds_padded = np.full(len(X_test), np.nan)
        lstm_rmse = np.nan

    predictions_df = pd.DataFrame({
        'Timestamp': test_timestamps,
        'True_Target': y_test,
        'SVR_Pred': svr_preds,
        'PLS_Pred': pls_preds,
        'LSTM_Pred': lstm_preds_padded
    })

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output_file) as writer:
        predictions_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Results saved to {args.output_file}")

if __name__ == '__main__':
    main()
