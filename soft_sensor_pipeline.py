import argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import copy

def find_time_column(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if any(name in str(col).lower() for name in common_names):
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except:
                pass

    for col in df.columns:
        if df[col].dtype != 'object':
            continue
        try:
            pd.to_datetime(df[col].head(10))
            df[col] = pd.to_datetime(df[col])
            return col
        except:
            pass

    raise ValueError("Could not find a time column.")

def align_data(lab_file, rt_file):
    lab_df = pd.read_excel(lab_file)
    rt_df = pd.read_excel(rt_file)

    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(rt_time_col)

    merged_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='backward', suffixes=('', '_rt'))

    rt_cols_to_check = rt_df.columns
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]
    rt_cols_in_merged = [c for c in rt_cols_in_merged if c != rt_time_col and c != lab_time_col]

    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')
    merged_df = merged_df.ffill().bfill()
    return merged_df, lab_time_col

def feature_selection(df, target_col, train_idx):
    numeric_df = df.select_dtypes(include=[np.number])
    if target_col not in numeric_df.columns:
        raise ValueError("Target column must be numeric.")

    train_df = numeric_df.iloc[train_idx]
    correlations = train_df.corr()[target_col].abs()
    selected_features = correlations[correlations > 0.1].index.tolist()
    if target_col in selected_features:
        selected_features.remove(target_col)

    return selected_features

def sequential_split(df):
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_idx = np.arange(0, train_end)
    val_idx = np.arange(train_end, val_end)
    test_idx = np.arange(val_end, n)

    return train_idx, val_idx, test_idx

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        out = self.fc(lstm_out[:, -1, :])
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

def train_lstm(X_train, y_train, X_val, y_val, input_size):
    best_loss = float('inf')
    best_model = None
    best_seq_len = 3

    hidden_sizes = [16, 32]
    seq_lengths = [3, 5]
    learning_rates = [0.01, 0.001]

    for seq_len in seq_lengths:
        if len(X_train) <= seq_len: continue

        X_train_seq, y_train_seq = create_sequences(X_train, y_train, seq_len)
        X_val_seq, y_val_seq = create_sequences(X_val, y_val, seq_len)

        train_loader = DataLoader(TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32),
                                                torch.tensor(y_train_seq, dtype=torch.float32)),
                                  batch_size=16, shuffle=True)

        for hidden_size in hidden_sizes:
            for lr in learning_rates:
                model = LSTMModel(input_size, hidden_size)
                criterion = nn.MSELoss()
                optimizer = optim.Adam(model.parameters(), lr=lr)

                for epoch in range(50):
                    model.train()
                    for batch_x, batch_y in train_loader:
                        optimizer.zero_grad()
                        output = model(batch_x)
                        loss = criterion(output.view(-1), batch_y.view(-1))
                        loss.backward()
                        optimizer.step()

                model.eval()
                with torch.no_grad():
                    val_output = model(torch.tensor(X_val_seq, dtype=torch.float32))
                    val_loss = criterion(val_output.view(-1), torch.tensor(y_val_seq, dtype=torch.float32).view(-1)).item()

                    if val_loss < best_loss:
                        best_loss = val_loss
                        best_model = copy.deepcopy(model)
                        best_seq_len = seq_len

    return best_model, best_seq_len

def main():
    parser = argparse.ArgumentParser(description="Soft Sensor Pipeline")
    parser.add_argument("lab_data_file", help="Path to lab data excel file")
    parser.add_argument("rt_data_file", help="Path to real-time data excel file")
    parser.add_argument("-o", "--output_file", default="output.xlsx", help="Path to output excel file")
    args = parser.parse_args()

    df, time_col = align_data(args.lab_data_file, args.rt_data_file)

    target_col = None
    lab_df = pd.read_excel(args.lab_data_file)
    for col in lab_df.columns:
        if col != find_time_column(lab_df):
            target_col = col
            break

    if not target_col:
        raise ValueError("Could not determine target column from lab data.")

    train_idx, val_idx, test_idx = sequential_split(df)

    selected_features = feature_selection(df, target_col, train_idx)
    if not selected_features:
        raise ValueError("No features selected.")

    X = df[selected_features].values
    y = df[target_col].values

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    # Predefined split for GridSearchCV
    # train_idx relative is 0 to len(train)-1, val_idx is len(train) to len(train)+len(val)-1
    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))
    test_fold = np.concatenate([-1 * np.ones(len(X_train)), np.zeros(len(X_val))])
    from sklearn.model_selection import PredefinedSplit
    ps = PredefinedSplit(test_fold)

    if len(X_val) == 0:
        cv = TimeSeriesSplit(n_splits=3) # Fallback
    else:
        cv = ps

    # SVR
    svr_pipe = Pipeline([('scaler', StandardScaler()), ('svr', SVR())])
    svr_param_grid = {'svr__C': [0.1, 1, 10], 'svr__gamma': ['scale', 'auto', 0.1, 1]}
    svr_grid = GridSearchCV(svr_pipe, svr_param_grid, cv=cv, scoring='neg_mean_squared_error')
    svr_grid.fit(X_train_val, y_train_val)
    svr_preds = svr_grid.predict(X_test)

    # PLS
    max_comp = min(X_train_val.shape[1], X_train_val.shape[0])
    if max_comp > 1:
        pls_comps = range(1, max_comp + 1)
    else:
        pls_comps = [1]

    pls_pipe = Pipeline([('scaler', StandardScaler()), ('pls', PLSRegression())])
    pls_param_grid = {'pls__n_components': list(pls_comps)}
    pls_grid = GridSearchCV(pls_pipe, pls_param_grid, cv=cv, scoring='neg_mean_squared_error')
    pls_grid.fit(X_train_val, y_train_val)
    pls_preds = pls_grid.predict(X_test).flatten()

    # LSTM
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    best_lstm, best_seq_len = train_lstm(X_train_scaled, y_train, X_val_scaled, y_val, input_size=X_train.shape[1])

    X_test_seq, _ = create_sequences(X_test_scaled, y_test, best_seq_len)
    best_lstm.eval()
    with torch.no_grad():
        if len(X_test_seq) > 0:
            lstm_preds_seq = best_lstm(torch.tensor(X_test_seq, dtype=torch.float32)).numpy().flatten()
            lstm_preds = np.concatenate([np.full(best_seq_len - 1, np.nan), lstm_preds_seq])
        else:
            lstm_preds = np.full(len(X_test), np.nan)

    # Metrics
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    valid_lstm_idx = ~np.isnan(lstm_preds)
    if valid_lstm_idx.sum() > 0:
        lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        lstm_rmse = np.nan

    # Output
    results_df = pd.DataFrame({
        'Timestamp': df[time_col].iloc[test_idx],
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
        results_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Results saved to {args.output_file}")

if __name__ == "__main__":
    main()
