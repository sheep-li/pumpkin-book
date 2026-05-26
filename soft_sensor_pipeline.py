import argparse
import pandas as pd
import numpy as np
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import PredefinedSplit, GridSearchCV
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
from torch.utils.data import DataLoader, TensorDataset

def find_time_column(df):
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if col.lower() in common_names:
            return col

    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            try:
                pd.to_datetime(df[col].head(10))
                return col
            except Exception:
                pass
    raise ValueError("Could not automatically detect the time column.")

def align_data(lab_df, rt_df):
    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    lab_df = lab_df.dropna(subset=[lab_time_col]).copy()
    rt_df = rt_df.dropna(subset=[rt_time_col]).copy()

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    merged_df = pd.merge_asof(
        lab_df, rt_df,
        left_on=lab_time_col, right_on=rt_time_col,
        direction='backward', suffixes=('', '_rt')
    )

    rt_cols_to_check = [col for col in rt_df.columns if col != rt_time_col]
    if len(rt_cols_to_check) > 0:
        merged_df = merged_df.dropna(subset=rt_cols_to_check, how='all')

    if rt_time_col in merged_df.columns and rt_time_col != lab_time_col:
        merged_df = merged_df.drop(columns=[rt_time_col])

    target_col = [col for col in lab_df.columns if col != lab_time_col]
    if target_col:
        merged_df = merged_df.dropna(subset=[target_col[0]])

    return merged_df, target_col[0]

def feature_selection(X_train, y_train):
    numeric_X = X_train.select_dtypes(include=[np.number])
    correlations = numeric_X.apply(lambda col: col.corr(y_train))
    selected_features = correlations[correlations.abs() > 0.1].index.tolist()
    return selected_features

def create_sequences(X, y, seq_length):
    xs = []
    ys = []
    for i in range(len(X) - seq_length + 1):
        xs.append(X.iloc[i:(i + seq_length)].values)
        ys.append(y.iloc[i + seq_length - 1])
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

def train_eval_lstm(X_train, y_train, X_val, y_val, X_test, y_test):
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_val_scaled = pd.DataFrame(scaler.transform(X_val), columns=X_val.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

    best_val_rmse = float('inf')
    best_hyperparams = {}
    best_model_state = None
    best_seq_length = 3

    for seq_length in [2, 3]:
        if len(X_train) <= seq_length or len(X_val) <= seq_length:
            continue

        X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train, seq_length)
        X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val, seq_length)

        X_train_t = torch.tensor(X_train_seq, dtype=torch.float32)
        y_train_t = torch.tensor(y_train_seq, dtype=torch.float32)
        X_val_t = torch.tensor(X_val_seq, dtype=torch.float32)
        y_val_t = torch.tensor(y_val_seq, dtype=torch.float32)

        train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=8, shuffle=False)

        for hidden_size in [16, 32]:
            for lr in [0.01, 0.001]:
                model = LSTMModel(input_size=X_train.shape[1], hidden_size=hidden_size)
                criterion = nn.MSELoss()
                optimizer = optim.Adam(model.parameters(), lr=lr)

                current_best_val_loss = float('inf')
                current_best_model_state = None

                epochs = 30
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
                        val_outputs = model(X_val_t)
                        val_loss = criterion(val_outputs.view(-1), y_val_t.view(-1)).item()
                        if val_loss < current_best_val_loss:
                            current_best_val_loss = val_loss
                            current_best_model_state = copy.deepcopy(model.state_dict())

                if current_best_val_loss < best_val_rmse:
                    best_val_rmse = current_best_val_loss
                    best_hyperparams = {'hidden_size': hidden_size, 'lr': lr, 'seq_length': seq_length}
                    best_model_state = current_best_model_state

    if best_model_state is None:
        return np.full(len(X_test), np.nan)

    best_seq_length = best_hyperparams['seq_length']
    X_test_seq, _ = create_sequences(X_test_scaled, y_test, best_seq_length)
    X_test_t = torch.tensor(X_test_seq, dtype=torch.float32)

    model = LSTMModel(input_size=X_train.shape[1], hidden_size=best_hyperparams['hidden_size'])
    model.load_state_dict(best_model_state)
    model.eval()
    with torch.no_grad():
        test_preds = model(X_test_t).view(-1).numpy()

    padded_preds = np.full(len(X_test), np.nan)
    padded_preds[best_seq_length - 1:] = test_preds

    return padded_preds

def main():
    parser = argparse.ArgumentParser(description="Soft Sensor Pipeline")
    parser.add_argument('lab_data', type=str)
    parser.add_argument('rt_data', type=str)
    parser.add_argument('-o', '--output', type=str, required=True)
    args = parser.parse_args()

    lab_df = pd.read_excel(args.lab_data)
    rt_df = pd.read_excel(args.rt_data)

    merged_df, target_col = align_data(lab_df, rt_df)

    n_samples = len(merged_df)
    train_end = int(0.7 * n_samples)
    val_end = int(0.85 * n_samples)

    train_df = merged_df.iloc[:train_end]
    val_df = merged_df.iloc[train_end:val_end]
    test_df = merged_df.iloc[val_end:]

    time_col = find_time_column(merged_df)

    X_train_full = train_df.drop(columns=[time_col, target_col])
    y_train = train_df[target_col]

    selected_features = feature_selection(X_train_full, y_train)

    if not selected_features:
        print("No features selected (all correlations < 0.1). Using all numeric features.")
        selected_features = X_train_full.select_dtypes(include=[np.number]).columns.tolist()

    X_train = train_df[selected_features]
    X_val = val_df[selected_features]
    y_val = val_df[target_col]
    X_test = test_df[selected_features]
    y_test = test_df[target_col]

    X_train_val = pd.concat([X_train, X_val], axis=0)
    y_train_val = pd.concat([y_train, y_val], axis=0)

    test_fold = np.zeros(len(X_train_val))
    test_fold[:len(X_train)] = -1
    ps = PredefinedSplit(test_fold)

    cv_strategy = ps if len(X_val) > 0 else 3

    # SVR
    svr_pipe = Pipeline([('scaler', StandardScaler()), ('svr', SVR())])
    svr_params = {'svr__C': [0.1, 1, 10], 'svr__gamma': ['scale', 'auto']}
    svr_grid = GridSearchCV(svr_pipe, svr_params, cv=cv_strategy, scoring='neg_mean_squared_error')
    svr_grid.fit(X_train_val, y_train_val)
    svr_preds = svr_grid.predict(X_test)

    # PLS
    max_components = min(len(selected_features), len(X_train_val))
    pls_pipe = Pipeline([('scaler', StandardScaler()), ('pls', PLSRegression())])
    pls_params = {'pls__n_components': range(1, max_components + 1)}
    pls_grid = GridSearchCV(pls_pipe, pls_params, cv=cv_strategy, scoring='neg_mean_squared_error')
    pls_grid.fit(X_train_val, y_train_val)
    pls_preds = pls_grid.predict(X_test).flatten()

    # LSTM
    lstm_preds = train_eval_lstm(X_train, y_train, X_val, y_val, X_test, y_test)

    # Metrics
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    valid_lstm_idx = ~np.isnan(lstm_preds)
    if valid_lstm_idx.sum() > 0:
        lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        lstm_rmse = np.nan

    # Outputs
    preds_df = test_df[[time_col, target_col]].copy()
    preds_df['SVR_Pred'] = svr_preds
    preds_df['PLS_Pred'] = pls_preds
    preds_df['LSTM_Pred'] = lstm_preds

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output) as writer:
        preds_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Pipeline executed. Outputs saved to {args.output}")

if __name__ == '__main__':
    main()
