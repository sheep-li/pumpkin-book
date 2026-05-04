import argparse
import pandas as pd
import numpy as np
import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.metrics import mean_squared_error

def find_time_column(df):
    common_headers = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in common_headers:
            return col

    # Check first 10 rows excluding numeric
    non_numeric_cols = df.select_dtypes(exclude=[np.number]).columns
    for col in non_numeric_cols:
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except Exception:
            continue
    raise ValueError("Could not automatically detect time column.")

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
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
    parser = argparse.ArgumentParser(description="Soft Sensing Data Alignment and Modeling Pipeline")
    parser.add_argument('lab_data_file', help="Laboratory data file (.xlsx)")
    parser.add_argument('rt_data_file', help="Real-time data file (.xlsx)")
    parser.add_argument('-o', '--output_file', required=True, help="Output file for predictions and metrics (.xlsx)")
    args = parser.parse_args()

    # Load data
    lab_df = pd.read_excel(args.lab_data_file)
    rt_df = pd.read_excel(args.rt_data_file)

    # Detect time columns
    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(by=lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(by=rt_time_col)

    # Target column is the first numeric column in lab data that is not the time column
    lab_numeric = lab_df.select_dtypes(include=[np.number]).columns
    if len(lab_numeric) == 0:
        raise ValueError("No target column found in laboratory data.")
    target_col = lab_numeric[0]

    # Align data
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    rt_cols_to_check = [col + '_rt' if col in lab_df.columns and col != rt_time_col else col for col in rt_df.columns if col != rt_time_col]
    rt_cols_to_check = [c for c in rt_cols_to_check if c in merged_df.columns]

    merged_df = merged_df.dropna(subset=rt_cols_to_check, how='all').reset_index(drop=True)
    merged_df = merged_df.ffill().bfill()

    # Sequential split
    n = len(merged_df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = merged_df.iloc[:train_end]
    val_df = merged_df.iloc[train_end:val_end]
    test_df = merged_df.iloc[val_end:]

    # Feature selection
    train_numeric = train_df.select_dtypes(include=[np.number])
    feature_cols = [c for c in train_numeric.columns if c != target_col]

    selected_features = []
    for col in feature_cols:
        corr = train_numeric[col].corr(train_numeric[target_col])
        if abs(corr) > 0.1:
            selected_features.append(col)

    if len(selected_features) == 0:
        print("Warning: No features selected with correlation > 0.1. Using all numeric features.")
        selected_features = feature_cols

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    # PredefinedSplit
    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))
    test_fold = np.concatenate([-1 * np.ones(len(X_train)), np.zeros(len(X_val))])
    ps = PredefinedSplit(test_fold)

    # SVR
    svr_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto', 0.1, 1],
        'svr__kernel': ['rbf']
    }
    svr_grid = GridSearchCV(svr_pipe, svr_param_grid, cv=ps, scoring='neg_root_mean_squared_error')
    svr_grid.fit(X_train_val, y_train_val)
    svr_best = svr_grid.best_estimator_
    svr_preds = svr_best.predict(X_test)
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5

    # PLS
    pls_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    max_components = min(3, len(selected_features), X_train.shape[0])
    pls_param_grid = {
        'pls__n_components': [i for i in range(1, max_components + 1)]
    }
    if not pls_param_grid['pls__n_components']:
        pls_param_grid['pls__n_components'] = [1]

    pls_grid = GridSearchCV(pls_pipe, pls_param_grid, cv=ps, scoring='neg_root_mean_squared_error')
    pls_grid.fit(X_train_val, y_train_val)
    pls_best = pls_grid.best_estimator_
    pls_preds = pls_best.predict(X_test).flatten()
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    # PyTorch LSTM
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train_scaled = scaler_X.fit_transform(X_train)
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()

    X_val_scaled = scaler_X.transform(X_val)
    y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1)).flatten()

    X_test_scaled = scaler_X.transform(X_test)
    y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).flatten()

    lstm_seq_lengths = [3, 5]
    lstm_hidden_sizes = [16, 32]
    lstm_lrs = [0.01, 0.001]

    best_lstm_model = None
    best_val_loss = float('inf')
    best_seq_len = 3

    for seq_len in lstm_seq_lengths:
        if len(X_train_scaled) < seq_len or len(X_val_scaled) < seq_len:
            continue

        X_tr_seq, y_tr_seq = create_sequences(X_train_scaled, y_train_scaled, seq_len)
        X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val_scaled, seq_len)

        train_data = TensorDataset(torch.tensor(X_tr_seq, dtype=torch.float32), torch.tensor(y_tr_seq, dtype=torch.float32))
        val_data = TensorDataset(torch.tensor(X_val_seq, dtype=torch.float32), torch.tensor(y_val_seq, dtype=torch.float32))

        train_loader = DataLoader(train_data, batch_size=16, shuffle=True)
        val_loader = DataLoader(val_data, batch_size=16, shuffle=False)

        for hidden_size in lstm_hidden_sizes:
            for lr in lstm_lrs:
                model = LSTMModel(input_size=len(selected_features), hidden_size=hidden_size)
                criterion = nn.MSELoss()
                optimizer = torch.optim.Adam(model.parameters(), lr=lr)

                patience = 5
                patience_counter = 0
                curr_best_val_loss = float('inf')
                best_model_state = None

                for epoch in range(50):
                    model.train()
                    for batch_x, batch_y in train_loader:
                        optimizer.zero_grad()
                        outputs = model(batch_x)
                        loss = criterion(outputs.view(-1), batch_y.view(-1))
                        loss.backward()
                        optimizer.step()

                    model.eval()
                    val_loss = 0.0
                    with torch.no_grad():
                        for batch_x, batch_y in val_loader:
                            outputs = model(batch_x)
                            loss = criterion(outputs.view(-1), batch_y.view(-1))
                            val_loss += loss.item() * batch_x.size(0)
                    val_loss /= len(val_data)

                    if val_loss < curr_best_val_loss:
                        curr_best_val_loss = val_loss
                        best_model_state = copy.deepcopy(model.state_dict())
                        patience_counter = 0
                    else:
                        patience_counter += 1

                    if patience_counter >= patience:
                        break

                if curr_best_val_loss < best_val_loss:
                    best_val_loss = curr_best_val_loss
                    if best_model_state is not None:
                        model.load_state_dict(best_model_state)
                    best_lstm_model = copy.deepcopy(model)
                    best_seq_len = seq_len

    if best_lstm_model is not None and len(X_test_scaled) >= best_seq_len:
        X_te_seq, _ = create_sequences(X_test_scaled, y_test_scaled, best_seq_len)
        best_lstm_model.eval()
        with torch.no_grad():
            preds = best_lstm_model(torch.tensor(X_te_seq, dtype=torch.float32)).view(-1).numpy()

        lstm_preds = scaler_y.inverse_transform(preds.reshape(-1, 1)).flatten()

        padded_preds = np.full(len(y_test), np.nan)
        padded_preds[best_seq_len - 1:] = lstm_preds

        valid_lstm_idx = ~np.isnan(padded_preds)
        if np.any(valid_lstm_idx):
            lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], padded_preds[valid_lstm_idx]) ** 0.5
        else:
            lstm_rmse = float('nan')
    else:
        padded_preds = np.full(len(y_test), np.nan)
        lstm_rmse = float('nan')

    results_df = test_df.copy()
    results_df['SVR_Preds'] = svr_preds
    results_df['PLS_Preds'] = pls_preds
    results_df['LSTM_Preds'] = padded_preds

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output_file) as writer:
        results_df.to_excel(writer, sheet_name='Test_Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

if __name__ == '__main__':
    main()
