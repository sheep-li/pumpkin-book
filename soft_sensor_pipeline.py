import argparse
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
import torch.optim as optim
import copy

def get_time_col(df):
    time_headers = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in time_headers:
            return col

    # Try parsing first 10 rows
    for col in df.columns:
        if df[col].dtype in ['int64', 'float64']:
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except:
            continue
    return None

def create_sequences(data, target, seq_length):
    xs = []
    ys = []
    for i in range(len(data) - seq_length + 1):
        x = data[i:(i + seq_length)]
        y = target[i + seq_length - 1]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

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
    parser = argparse.ArgumentParser(description="Soft Sensing Machine Learning Pipeline")
    parser.add_argument("lab_data_file", help="Path to the laboratory data file (.xlsx)")
    parser.add_argument("rt_data_file", help="Path to the real-time data file (.xlsx)")
    parser.add_argument("-o", "--output", help="Path to the output file (.xlsx)", required=True)
    args = parser.parse_args()

    # Load data
    lab_data = pd.read_excel(args.lab_data_file)
    rt_data = pd.read_excel(args.rt_data_file)

    lab_time_col = get_time_col(lab_data)
    rt_time_col = get_time_col(rt_data)

    if not lab_time_col or not rt_time_col:
        print("Could not detect time column in one or both files.")
        return

    # Convert to datetime and sort
    lab_data[lab_time_col] = pd.to_datetime(lab_data[lab_time_col])
    rt_data[rt_time_col] = pd.to_datetime(rt_data[rt_time_col])

    lab_data = lab_data.sort_values(by=lab_time_col)
    rt_data = rt_data.sort_values(by=rt_time_col)

    # Identify target column (first non-time column in lab data)
    target_col = [col for col in lab_data.columns if col != lab_time_col][0]

    # Align data
    aligned_data = pd.merge_asof(
        lab_data,
        rt_data,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    rt_cols_to_check = [col for col in rt_data.columns if col != rt_time_col]
    if len(rt_cols_to_check) > 0:
        aligned_data = aligned_data.dropna(subset=rt_cols_to_check, how='all')
        aligned_data[rt_cols_to_check] = aligned_data[rt_cols_to_check].ffill().bfill()

    aligned_data = aligned_data.dropna(subset=[target_col])

    # Split data chronologically
    n = len(aligned_data)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_data = aligned_data.iloc[:train_end]
    val_data = aligned_data.iloc[train_end:val_end]
    test_data = aligned_data.iloc[val_end:]

    # Feature selection on training data
    numeric_cols = train_data.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [col for col in numeric_cols if col != target_col]

    correlations = train_data[feature_cols].apply(lambda x: x.corr(train_data[target_col]))
    selected_features = correlations[abs(correlations) > 0.1].index.tolist()

    if len(selected_features) == 0:
        print("No features selected based on correlation. Using all available numeric features.")
        selected_features = feature_cols

    X_train = train_data[selected_features].values
    y_train = train_data[target_col].values
    X_val = val_data[selected_features].values
    y_val = val_data[target_col].values
    X_test = test_data[selected_features].values
    y_test = test_data[target_col].values

    # Combine train and val for GridSearchCV
    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))
    test_fold = np.concatenate([np.full(len(X_train), -1), np.zeros(len(X_val))])
    ps = PredefinedSplit(test_fold)

    # Evaluate Models
    results = {'SVR': {}, 'PLS': {}, 'LSTM': {}}
    predictions = pd.DataFrame()
    predictions[lab_time_col] = test_data[lab_time_col].values
    predictions['Actual'] = y_test

    # SVR
    svr_pipeline = Pipeline([('scaler', StandardScaler()), ('svr', SVR())])
    svr_param_grid = {'svr__C': [0.1, 1, 10], 'svr__gamma': ['scale', 'auto', 0.1, 1]}
    try:
        svr_grid = GridSearchCV(svr_pipeline, svr_param_grid, cv=ps, scoring='neg_root_mean_squared_error')
        svr_grid.fit(X_train_val, y_train_val)
    except ValueError:
        svr_grid = GridSearchCV(svr_pipeline, svr_param_grid, cv=3, scoring='neg_root_mean_squared_error')
        svr_grid.fit(X_train_val, y_train_val)

    svr_best = svr_grid.best_estimator_
    svr_preds = svr_best.predict(X_test)
    predictions['SVR_Pred'] = svr_preds
    results['SVR']['RMSE'] = mean_squared_error(y_test, svr_preds) ** 0.5

    # PLS
    max_components = min(X_train_val.shape[1], X_train_val.shape[0])
    pls_pipeline = Pipeline([('scaler', StandardScaler()), ('pls', PLSRegression())])
    pls_param_grid = {'pls__n_components': range(1, max_components + 1)}
    try:
        pls_grid = GridSearchCV(pls_pipeline, pls_param_grid, cv=ps, scoring='neg_root_mean_squared_error')
        pls_grid.fit(X_train_val, y_train_val)
    except ValueError:
        pls_grid = GridSearchCV(pls_pipeline, pls_param_grid, cv=3, scoring='neg_root_mean_squared_error')
        pls_grid.fit(X_train_val, y_train_val)

    pls_best = pls_grid.best_estimator_
    pls_preds = pls_best.predict(X_test).flatten()
    predictions['PLS_Pred'] = pls_preds
    results['PLS']['RMSE'] = mean_squared_error(y_test, pls_preds) ** 0.5

    # LSTM
    scaler = StandardScaler()
    X_train_val_scaled = scaler.fit_transform(X_train_val)
    X_train_scaled = scaler.transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    best_lstm_model = None
    best_val_loss = float('inf')
    best_seq_len = 1

    seq_lengths = [1, 2, 3]
    hidden_sizes = [16, 32]
    lrs = [0.01, 0.001]

    for seq_len in seq_lengths:
        if len(X_train_scaled) <= seq_len or len(X_val_scaled) <= seq_len:
             continue

        X_tr_seq, y_tr_seq = create_sequences(X_train_scaled, y_train, seq_len)
        X_va_seq, y_va_seq = create_sequences(X_val_scaled, y_val, seq_len)

        X_tr_t = torch.tensor(X_tr_seq, dtype=torch.float32)
        y_tr_t = torch.tensor(y_tr_seq, dtype=torch.float32).view(-1, 1)
        X_va_t = torch.tensor(X_va_seq, dtype=torch.float32)
        y_va_t = torch.tensor(y_va_seq, dtype=torch.float32).view(-1, 1)

        for hidden_size in hidden_sizes:
            for lr in lrs:
                model = LSTMModel(input_size=len(selected_features), hidden_size=hidden_size)
                criterion = nn.MSELoss()
                optimizer = optim.Adam(model.parameters(), lr=lr)

                epochs = 50
                for epoch in range(epochs):
                    model.train()
                    optimizer.zero_grad()
                    outputs = model(X_tr_t)
                    loss = criterion(outputs.view(-1), y_tr_t.view(-1))
                    loss.backward()
                    optimizer.step()

                model.eval()
                with torch.no_grad():
                    val_outputs = model(X_va_t)
                    val_loss = criterion(val_outputs.view(-1), y_va_t.view(-1)).item()

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_lstm_model = copy.deepcopy(model)
                    best_seq_len = seq_len

    if best_lstm_model is not None and len(X_test_scaled) >= best_seq_len:
        X_te_seq, _ = create_sequences(X_test_scaled, y_test, best_seq_len)
        X_te_t = torch.tensor(X_te_seq, dtype=torch.float32)

        best_lstm_model.eval()
        with torch.no_grad():
            lstm_preds = best_lstm_model(X_te_t).view(-1).numpy()

        padded_lstm_preds = np.full(len(X_test_scaled), np.nan)
        padded_lstm_preds[best_seq_len - 1:] = lstm_preds
        predictions['LSTM_Pred'] = padded_lstm_preds

        valid_lstm_idx = ~np.isnan(padded_lstm_preds)
        if valid_lstm_idx.sum() > 0:
             results['LSTM']['RMSE'] = mean_squared_error(y_test[valid_lstm_idx], padded_lstm_preds[valid_lstm_idx]) ** 0.5
        else:
             results['LSTM']['RMSE'] = np.nan
    else:
        predictions['LSTM_Pred'] = np.nan
        results['LSTM']['RMSE'] = np.nan

    # Output to Excel
    metrics_df = pd.DataFrame(results).T

    with pd.ExcelWriter(args.output) as writer:
        predictions.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics')

if __name__ == "__main__":
    main()
