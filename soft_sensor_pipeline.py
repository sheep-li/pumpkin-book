import argparse
import pandas as pd
import numpy as np
import copy
import torch
import torch.nn as nn
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.metrics import mean_squared_error
from torch.utils.data import TensorDataset, DataLoader

def detect_time_col(df):
    possible_names = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in possible_names:
            return col

    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except:
            continue
    raise ValueError("Could not detect time column")

def align_data(lab_file, rt_file):
    lab_df = pd.read_excel(lab_file)
    rt_df = pd.read_excel(rt_file)

    lab_time_col = detect_time_col(lab_df)
    rt_time_col = detect_time_col(rt_df)

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(by=lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(by=rt_time_col)

    lab_df = lab_df.ffill().bfill()
    rt_df = rt_df.ffill().bfill()

    merged_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='backward', suffixes=('', '_rt'))

    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]
    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    target_cols = [c for c in lab_df.columns if c != lab_time_col]
    target_col = target_cols[0]

    return merged_df, lab_time_col, target_col

def create_lstm_sequences(X, y, seq_length):
    Xs, ys = [], []
    for i in range(len(X) - seq_length + 1):
        Xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length - 1])
    return np.array(Xs), np.array(ys)

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def main():
    parser = argparse.ArgumentParser(description="Soft Sensor Pipeline")
    parser.add_argument("lab_data_file", help="Path to laboratory data Excel file")
    parser.add_argument("rt_data_file", help="Path to real-time data Excel file")
    parser.add_argument("-o", "--output_file", required=True, help="Path to output Excel file")
    args = parser.parse_args()

    merged_df, time_col, target_col = align_data(args.lab_data_file, args.rt_data_file)

    n_samples = len(merged_df)
    if n_samples == 0:
        raise ValueError("Merged dataset is empty. Check your data alignment.")

    train_end = int(0.7 * n_samples)
    val_end = int(0.85 * n_samples)

    train_df = merged_df.iloc[:train_end]
    val_df = merged_df.iloc[train_end:val_end]
    test_df = merged_df.iloc[val_end:]

    numeric_cols = train_df.select_dtypes(include=[np.number]).columns
    feature_cols = [c for c in numeric_cols if c != target_col and c != time_col]

    correlations = train_df[feature_cols].apply(lambda x: x.corr(train_df[target_col]))
    selected_features = correlations[correlations.abs() > 0.1].index.tolist()

    if len(selected_features) == 0:
        selected_features = feature_cols

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    X_cv = np.vstack((X_train, X_val))
    y_cv = np.concatenate((y_train, y_val))
    test_fold = np.concatenate([-1 * np.ones(len(X_train)), np.zeros(len(X_val))])
    ps = PredefinedSplit(test_fold)

    cv_strategy = ps if len(X_val) > 0 else 3

    # SVR
    svr_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_param_grid = {'svr__C': [0.1, 1, 10], 'svr__gamma': ['scale', 'auto']}
    svr_grid = GridSearchCV(svr_pipe, svr_param_grid, cv=cv_strategy, scoring='neg_mean_squared_error', error_score='raise')
    svr_grid.fit(X_cv, y_cv)
    svr_best = svr_grid.best_estimator_
    svr_preds = svr_best.predict(X_test)

    # PLS
    pls_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    max_comp = max(1, min(len(selected_features), len(X_train)))
    pls_param_grid = {'pls__n_components': list(range(1, max_comp + 1))}
    pls_grid = GridSearchCV(pls_pipe, pls_param_grid, cv=cv_strategy, scoring='neg_mean_squared_error', error_score='raise')
    pls_grid.fit(X_cv, y_cv)
    pls_best = pls_grid.best_estimator_
    pls_preds = pls_best.predict(X_test).flatten()

    # LSTM
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    seq_lengths = [2, 3]
    hidden_sizes = [16, 32]
    lrs = [0.01, 0.001]

    best_lstm_val_loss = float('inf')
    best_lstm_model = None
    best_seq_length = 2

    for seq_length in seq_lengths:
        if len(X_train_scaled) < seq_length or len(X_val_scaled) < seq_length:
            continue

        X_tr_seq, y_tr_seq = create_lstm_sequences(X_train_scaled, y_train, seq_length)
        X_va_seq, y_va_seq = create_lstm_sequences(X_val_scaled, y_val, seq_length)

        train_data = TensorDataset(torch.tensor(X_tr_seq, dtype=torch.float32), torch.tensor(y_tr_seq, dtype=torch.float32))
        train_loader = DataLoader(train_data, batch_size=16, shuffle=False)

        for hidden_size in hidden_sizes:
            for lr in lrs:
                model = LSTMModel(len(selected_features), hidden_size)
                criterion = nn.MSELoss()
                optimizer = torch.optim.Adam(model.parameters(), lr=lr)

                patience = 5
                patience_counter = 0
                best_loss_for_this_model = float('inf')
                best_model_state = None

                for epoch in range(50):
                    model.train()
                    for batch_X, batch_y in train_loader:
                        optimizer.zero_grad()
                        outputs = model(batch_X)
                        loss = criterion(outputs.view(-1), batch_y.view(-1))
                        loss.backward()
                        optimizer.step()

                    model.eval()
                    with torch.no_grad():
                        va_outputs = model(torch.tensor(X_va_seq, dtype=torch.float32))
                        va_loss = criterion(va_outputs.view(-1), torch.tensor(y_va_seq, dtype=torch.float32).view(-1)).item()

                    if va_loss < best_loss_for_this_model:
                        best_loss_for_this_model = va_loss
                        best_model_state = copy.deepcopy(model.state_dict())
                        patience_counter = 0
                    else:
                        patience_counter += 1

                    if patience_counter >= patience:
                        break

                if best_loss_for_this_model < best_lstm_val_loss:
                    best_lstm_val_loss = best_loss_for_this_model
                    best_lstm_model = LSTMModel(len(selected_features), hidden_size)
                    best_lstm_model.load_state_dict(best_model_state)
                    best_seq_length = seq_length

    if best_lstm_model is not None:
        if len(X_test_scaled) >= best_seq_length:
            X_te_seq, y_te_seq = create_lstm_sequences(X_test_scaled, y_test, best_seq_length)
            best_lstm_model.eval()
            with torch.no_grad():
                lstm_preds_raw = best_lstm_model(torch.tensor(X_te_seq, dtype=torch.float32)).view(-1).numpy()

            pad = np.full(best_seq_length - 1, np.nan)
            lstm_preds = np.concatenate([pad, lstm_preds_raw])
        else:
            lstm_preds = np.full(len(X_test), np.nan)
    else:
        lstm_preds = np.full(len(X_test), np.nan)

    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    valid_lstm_idx = ~np.isnan(lstm_preds)
    if valid_lstm_idx.sum() > 0:
        lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        lstm_rmse = np.nan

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

if __name__ == '__main__':
    main()
