import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import copy
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.metrics import mean_squared_error
import warnings

warnings.filterwarnings('ignore')

def get_time_col(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Try parsing first 10 rows
    for col in df.columns:
        if df[col].dtype in [np.float64, np.int64]:
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except:
            pass

    # Check common names
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if any(name in col.lower() for name in common_names):
            return col
    raise ValueError("Could not auto-detect time column.")

def load_and_align_data(lab_path, rt_path):
    lab_df = pd.read_excel(lab_path)
    rt_df = pd.read_excel(rt_path)

    lab_time = get_time_col(lab_df)
    rt_time = get_time_col(rt_df)

    lab_df[lab_time] = pd.to_datetime(lab_df[lab_time])
    rt_df[rt_time] = pd.to_datetime(rt_df[rt_time])

    lab_df = lab_df.dropna(subset=[lab_time]).sort_values(by=lab_time)
    rt_df = rt_df.dropna(subset=[rt_time]).sort_values(by=rt_time)

    rt_cols = [c for c in rt_df.columns if c != rt_time]

    merged = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time,
        right_on=rt_time,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Find overlapping rt columns and drop missing matching rt values
    merged_rt_cols = [c + '_rt' if c in lab_df.columns and c != lab_time else c for c in rt_cols]
    merged = merged.dropna(subset=merged_rt_cols, how='all')
    merged = merged.ffill().bfill()

    target_col = [c for c in lab_df.columns if c != lab_time and pd.api.types.is_numeric_dtype(lab_df[c])][0]

    return merged, lab_time, merged_rt_cols, target_col

def feature_selection(df, features, target):
    correlations = df[features].corrwith(df[target]).abs()
    selected_features = correlations[correlations > 0.1].index.tolist()
    if not selected_features:
        selected_features = correlations.nlargest(5).index.tolist()
    return selected_features

def split_data(df, time_col):
    df = df.sort_values(by=time_col).reset_index(drop=True)
    n = len(df)
    train_end = int(0.7 * n)
    val_end = int(0.85 * n)

    train = df.iloc[:train_end]
    val = df.iloc[train_end:val_end]
    test = df.iloc[val_end:]
    return train, val, test

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def create_sequences(X, y, seq_length=5):
    Xs, ys = [], []
    for i in range(len(X) - seq_length + 1):
        Xs.append(X[i:i+seq_length])
        ys.append(y[i+seq_length-1])
    return np.array(Xs), np.array(ys)

def train_lstm(X_train, y_train, X_val, y_val, input_size, seq_length=5, epochs=100, lr=0.01):
    X_train_seq, y_train_seq = create_sequences(X_train, y_train, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val, y_val, seq_length)

    X_train_t = torch.tensor(X_train_seq, dtype=torch.float32)
    y_train_t = torch.tensor(y_train_seq, dtype=torch.float32).view(-1, 1)

    model = LSTMModel(input_size)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_loss = np.inf
    best_model = None

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        out = model(X_train_t)
        loss = criterion(out.view(-1), y_train_t.view(-1))
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_out = model(torch.tensor(X_val_seq, dtype=torch.float32))
            val_loss = criterion(val_out.view(-1), torch.tensor(y_val_seq, dtype=torch.float32).view(-1))

            if val_loss < best_loss:
                best_loss = val_loss
                best_model = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_model)
    return model

def predict_lstm(model, X, seq_length=5):
    model.eval()
    if len(X) < seq_length:
        return np.full(len(X), np.nan)

    Xs = []
    for i in range(len(X) - seq_length + 1):
        Xs.append(X[i:i+seq_length])

    X_t = torch.tensor(np.array(Xs), dtype=torch.float32)
    with torch.no_grad():
        preds = model(X_t).numpy().flatten()

    padded_preds = np.full(len(X), np.nan)
    padded_preds[seq_length-1:] = preds
    return padded_preds

def main(lab_path, rt_path, output_path):
    print("Loading and aligning data...")
    df, time_col, rt_cols, target_col = load_and_align_data(lab_path, rt_path)

    print(f"Time column: {time_col}, Target: {target_col}")

    selected_features = feature_selection(df, rt_cols, target_col)
    print(f"Selected features: {selected_features}")

    train_df, val_df, test_df = split_data(df, time_col)

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train = scaler_X.fit_transform(train_df[selected_features])
    y_train = scaler_y.fit_transform(train_df[[target_col]]).flatten()

    X_val = scaler_X.transform(val_df[selected_features])
    y_val = scaler_y.transform(val_df[[target_col]]).flatten()

    X_test = scaler_X.transform(test_df[selected_features])
    y_test = scaler_y.transform(test_df[[target_col]]).flatten()

    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))

    test_fold = np.zeros(len(X_train_val))
    test_fold[:len(X_train)] = -1
    ps = PredefinedSplit(test_fold)

    print("Training SVR...")
    svr_params = {'C': [0.1, 1, 10], 'gamma': ['scale', 0.1, 1]}
    svr_grid = GridSearchCV(SVR(), svr_params, cv=ps, scoring='neg_mean_squared_error', error_score='raise')
    try:
        svr_grid.fit(X_train_val, y_train_val)
        svr_best = svr_grid.best_estimator_
    except ValueError:
        print("Predefined split failed for SVR, falling back to 3-fold CV...")
        svr_grid_fallback = GridSearchCV(SVR(), svr_params, cv=3, scoring='neg_mean_squared_error')
        svr_grid_fallback.fit(X_train_val, y_train_val)
        svr_best = svr_grid_fallback.best_estimator_

    svr_preds = svr_best.predict(X_test)
    svr_preds_orig = scaler_y.inverse_transform(svr_preds.reshape(-1, 1)).flatten()
    svr_rmse = mean_squared_error(test_df[target_col], svr_preds_orig) ** 0.5

    print("Training PLS...")
    max_comp = min(len(selected_features), len(X_train_val))
    pls_params = {'n_components': range(1, max_comp + 1)}
    pls_grid = GridSearchCV(PLSRegression(), pls_params, cv=ps, scoring='neg_mean_squared_error', error_score='raise')
    try:
        pls_grid.fit(X_train_val, y_train_val)
        pls_best = pls_grid.best_estimator_
    except ValueError:
        print("Predefined split failed for PLS, falling back to 3-fold CV...")
        pls_grid_fallback = GridSearchCV(PLSRegression(), pls_params, cv=3, scoring='neg_mean_squared_error')
        pls_grid_fallback.fit(X_train_val, y_train_val)
        pls_best = pls_grid_fallback.best_estimator_

    pls_preds = pls_best.predict(X_test).flatten()
    pls_preds_orig = scaler_y.inverse_transform(pls_preds.reshape(-1, 1)).flatten()
    pls_rmse = mean_squared_error(test_df[target_col], pls_preds_orig) ** 0.5

    print("Training LSTM...")
    seq_length = min(5, len(X_train)//2)
    lstm_model = train_lstm(X_train, y_train, X_val, y_val, input_size=len(selected_features), seq_length=seq_length)
    lstm_preds = predict_lstm(lstm_model, X_test, seq_length)

    valid_idx = ~np.isnan(lstm_preds)
    if valid_idx.any():
        lstm_preds_orig = scaler_y.inverse_transform(lstm_preds[valid_idx].reshape(-1, 1)).flatten()
        padded_lstm_orig = np.full(len(lstm_preds), np.nan)
        padded_lstm_orig[valid_idx] = lstm_preds_orig
        lstm_rmse = mean_squared_error(test_df[target_col].values[valid_idx], lstm_preds_orig) ** 0.5
    else:
        padded_lstm_orig = np.full(len(lstm_preds), np.nan)
        lstm_rmse = np.nan

    results_df = pd.DataFrame({
        'Timestamp': test_df[time_col],
        'True_Value': test_df[target_col],
        'SVR_Pred': svr_preds_orig,
        'PLS_Pred': pls_preds_orig,
        'LSTM_Pred': padded_lstm_orig
    })

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(output_path) as writer:
        results_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Results saved to {output_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Soft Sensor Pipeline')
    parser.add_argument('lab_data', help='Path to laboratory data xlsx')
    parser.add_argument('rt_data', help='Path to real-time data xlsx')
    parser.add_argument('-o', '--output', default='output.xlsx', help='Output xlsx file')

    args = parser.parse_args()
    main(args.lab_data, args.rt_data, args.output)
