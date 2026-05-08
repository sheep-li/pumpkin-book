import argparse
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import PredefinedSplit, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

def detect_time_column(df):
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # Try parsing
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except Exception:
            continue
    raise ValueError("Could not auto-detect time column.")

def align_data(lab_df, rt_df):
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    lab_df = lab_df.dropna(subset=[lab_time_col]).copy()
    rt_df = rt_df.dropna(subset=[rt_time_col]).copy()

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.sort_values(lab_time_col)
    rt_df = rt_df.sort_values(rt_time_col)

    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    rt_cols_to_check = [col + '_rt' if col in lab_df.columns and col != rt_time_col else col for col in rt_df.columns if col != rt_time_col]
    merged_df = merged_df.dropna(subset=rt_cols_to_check, how='all').reset_index(drop=True)

    # Fill missing values
    merged_df = merged_df.ffill().bfill()

    return merged_df, lab_time_col

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.linear = nn.Linear(hidden_size, 1)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        out = self.linear(lstm_out[:, -1, :])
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

def train_lstm(X_train, y_train, X_val, y_val, seq_length=3, epochs=100, patience=10):
    input_size = X_train.shape[1]

    X_train_seq, y_train_seq = create_sequences(X_train, y_train, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val, y_val, seq_length)

    X_train_t = torch.tensor(X_train_seq, dtype=torch.float32)
    y_train_t = torch.tensor(y_train_seq, dtype=torch.float32)
    X_val_t = torch.tensor(X_val_seq, dtype=torch.float32)
    y_val_t = torch.tensor(y_val_seq, dtype=torch.float32)

    best_val_loss = float('inf')
    best_model = None
    best_params = None

    for hidden_size in [16, 32]:
        for lr in [0.01, 0.001]:
            model = LSTMModel(input_size, hidden_size)
            criterion = nn.MSELoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)

            epochs_no_improve = 0
            curr_best_val_loss = float('inf')
            curr_best_model = None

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
                    val_loss = criterion(val_out.view(-1), y_val_t.view(-1)).item()

                if val_loss < curr_best_val_loss:
                    curr_best_val_loss = val_loss
                    curr_best_model = copy.deepcopy(model)
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1

                if epochs_no_improve >= patience:
                    break

            if curr_best_val_loss < best_val_loss:
                best_val_loss = curr_best_val_loss
                best_model = curr_best_model
                best_params = {'hidden_size': hidden_size, 'lr': lr, 'seq_length': seq_length}

    return best_model, best_params, seq_length

def predict_lstm(model, X_test, y_test_len, seq_length):
    model.eval()
    if len(X_test) < seq_length:
        return np.full(y_test_len, np.nan)

    xs = []
    for i in range(len(X_test) - seq_length + 1):
        x = X_test[i:(i + seq_length)]
        xs.append(x)

    X_test_t = torch.tensor(np.array(xs), dtype=torch.float32)
    with torch.no_grad():
        preds = model(X_test_t).view(-1).numpy()

    # Pad predictions to match original length
    padded_preds = np.full(len(X_test), np.nan)
    padded_preds[seq_length - 1:] = preds
    return padded_preds

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Pipeline")
    parser.add_argument("lab_data", help="Laboratory data file (.xlsx)")
    parser.add_argument("rt_data", help="Real-time data file (.xlsx)")
    parser.add_argument("-o", "--output", required=True, help="Output results file (.xlsx)")
    args = parser.parse_args()

    lab_df = pd.read_excel(args.lab_data)
    rt_df = pd.read_excel(args.rt_data)

    merged_df, time_col = align_data(lab_df, rt_df)

    # Assuming target is the first numeric column from lab_data
    # Determine target column
    lab_numeric_cols = [c for c in lab_df.columns if pd.api.types.is_numeric_dtype(lab_df[c])]
    if not lab_numeric_cols:
        raise ValueError("No numeric columns found in lab data to use as target.")
    target_col = lab_numeric_cols[0]

    # Split data (70% train, 15% val, 15% test)
    n = len(merged_df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = merged_df.iloc[:train_end]
    val_df = merged_df.iloc[train_end:val_end]
    test_df = merged_df.iloc[val_end:]

    # Feature selection (using only train data)
    numeric_cols = [c for c in train_df.columns if pd.api.types.is_numeric_dtype(train_df[c]) and c != target_col]
    correlations = train_df[numeric_cols].corrwith(train_df[target_col]).abs()
    selected_features = correlations[correlations > 0.1].index.tolist()

    if not selected_features:
        raise ValueError("No features selected (correlation < 0.1).")

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    # Combine train and val for GridSearchCV with PredefinedSplit
    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))
    test_fold = np.concatenate([-1 * np.ones(len(X_train)), np.zeros(len(X_val))])
    ps = PredefinedSplit(test_fold)

    # 1. SVR
    svr_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto', 0.1, 0.01]
    }
    svr_grid = GridSearchCV(svr_pipe, svr_param_grid, cv=ps, scoring='neg_root_mean_squared_error')
    svr_grid.fit(X_train_val, y_train_val)
    svr_preds = svr_grid.predict(X_test)
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5

    # 2. PLS
    max_components = min(len(selected_features), len(X_train))
    pls_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    pls_param_grid = {
        'pls__n_components': range(1, max_components + 1)
    }
    pls_grid = GridSearchCV(pls_pipe, pls_param_grid, cv=ps, scoring='neg_root_mean_squared_error')
    pls_grid.fit(X_train_val, y_train_val)
    pls_preds = pls_grid.predict(X_test).flatten()
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    # 3. LSTM
    # Scale data for LSTM
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    lstm_model, lstm_params, seq_length = train_lstm(X_train_scaled, y_train, X_val_scaled, y_val)
    lstm_preds = predict_lstm(lstm_model, X_test_scaled, len(y_test), seq_length)

    valid_lstm_idx = ~np.isnan(lstm_preds)
    if np.any(valid_lstm_idx):
        lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        lstm_rmse = np.nan

    # Output results
    results_df = test_df.copy()
    results_df['SVR_Pred'] = svr_preds
    results_df['PLS_Pred'] = pls_preds
    results_df['LSTM_Pred'] = lstm_preds

    metrics = [
        {'Model': 'SVR', 'RMSE': svr_rmse, 'Best_Params': str(svr_grid.best_params_)},
        {'Model': 'PLS', 'RMSE': pls_rmse, 'Best_Params': str(pls_grid.best_params_)},
        {'Model': 'LSTM', 'RMSE': lstm_rmse, 'Best_Params': str(lstm_params)}
    ]
    metrics_df = pd.DataFrame(metrics)

    with pd.ExcelWriter(args.output) as writer:
        results_df.to_excel(writer, sheet_name='Test_Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Pipeline complete. Results saved to {args.output}")
    for metric in metrics:
        print(f"{metric['Model']} RMSE: {metric['RMSE']:.4f}")

if __name__ == "__main__":
    main()
