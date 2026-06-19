import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, PredefinedSplit, KFold
from sklearn.metrics import mean_squared_error
import copy
import warnings

warnings.filterwarnings("ignore")

def detect_time_column(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    keywords = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if any(kw in str(col).lower() for kw in keywords):
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except:
                pass

    for col in df.columns:
        if df[col].dtype == object or df[col].dtype == str:
            try:
                pd.to_datetime(df[col].head(10))
                df[col] = pd.to_datetime(df[col])
                return col
            except:
                pass
    raise ValueError("Could not automatically detect time column.")

def align_data(lab_df, rt_df):
    lab_time = detect_time_column(lab_df)
    rt_time = detect_time_column(rt_df)

    lab_df[lab_time] = pd.to_datetime(lab_df[lab_time])
    rt_df[rt_time] = pd.to_datetime(rt_df[rt_time])

    lab_df = lab_df.dropna(subset=[lab_time]).sort_values(by=lab_time)
    rt_df = rt_df.dropna(subset=[rt_time]).sort_values(by=rt_time)

    rt_df = rt_df.ffill().bfill()

    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time]

    merged_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time, right_on=rt_time, direction='backward', suffixes=('', '_rt'))

    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time else c for c in rt_cols_to_check]

    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    if rt_time != lab_time and rt_time in merged_df.columns:
        merged_df = merged_df.drop(columns=[rt_time])

    return merged_df, lab_time

def split_data(df):
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    return train_df, val_df, test_df

def feature_selection(train_df, target_col):
    numeric_df = train_df.select_dtypes(include=[np.number])
    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column '{target_col}' is not numeric.")

    correlations = numeric_df.corr()[target_col].drop(target_col)
    selected_features = correlations[correlations.abs() > 0.1].index.tolist()
    return selected_features

def get_predefined_split(X_train, X_val):
    if len(X_val) > 0:
        test_fold = np.concatenate([
            -1 * np.ones(len(X_train)),
            np.zeros(len(X_val))
        ])
        return PredefinedSplit(test_fold)
    else:
        return KFold(n_splits=3)

def train_svr(X_train_full, y_train_full, cv_split):
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])

    param_grid = {
        'svr__C': [0.1, 1.0, 10.0],
        'svr__gamma': ['scale', 'auto', 0.1, 0.01]
    }

    grid = GridSearchCV(pipeline, param_grid, cv=cv_split, scoring='neg_mean_squared_error', n_jobs=-1)
    grid.fit(X_train_full, y_train_full)
    return grid.best_estimator_

def train_pls(X_train_full, y_train_full, cv_split):
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])

    n_samples, n_features = X_train_full.shape
    max_components = min(n_features, n_samples)
    if max_components < 1:
        max_components = 1

    param_grid = {
        'pls__n_components': range(1, max_components + 1)
    }

    grid = GridSearchCV(pipeline, param_grid, cv=cv_split, scoring='neg_mean_squared_error', n_jobs=-1)
    grid.fit(X_train_full, y_train_full)
    return grid.best_estimator_

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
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

def train_lstm(X_train, y_train, X_val, y_val, seq_lengths=[3, 5], hidden_sizes=[16, 32]):
    best_model = None
    best_loss = float('inf')
    best_seq_length = 3

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    if len(X_val) > 0:
        X_val_scaled = scaler.transform(X_val)
    else:
        val_idx = int(len(X_train_scaled) * 0.8)
        if val_idx == 0:
            val_idx = 1
        X_val_scaled = X_train_scaled[val_idx:]
        y_val = y_train[val_idx:]
        X_train_scaled = X_train_scaled[:val_idx]
        y_train = y_train[:val_idx]

    for seq_length in seq_lengths:
        for hidden_size in hidden_sizes:
            if len(X_train_scaled) < seq_length or len(X_val_scaled) < seq_length:
                continue

            X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train, seq_length)
            X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val, seq_length)

            if len(X_train_seq) == 0 or len(X_val_seq) == 0:
                continue

            model = LSTMModel(input_size=X_train_scaled.shape[1], hidden_size=hidden_size)
            criterion = nn.MSELoss()
            optimizer = optim.Adam(model.parameters(), lr=0.01)

            train_tensors = torch.tensor(X_train_seq, dtype=torch.float32)
            y_train_tensors = torch.tensor(y_train_seq, dtype=torch.float32)
            val_tensors = torch.tensor(X_val_seq, dtype=torch.float32)
            y_val_tensors = torch.tensor(y_val_seq, dtype=torch.float32)

            patience = 10
            best_epoch_loss = float('inf')
            early_stop_counter = 0
            best_epoch_model = None

            for epoch in range(100):
                model.train()
                optimizer.zero_grad()
                outputs = model(train_tensors)
                loss = criterion(outputs.view(-1), y_train_tensors.view(-1))
                loss.backward()
                optimizer.step()

                model.eval()
                with torch.no_grad():
                    val_outputs = model(val_tensors)
                    val_loss = criterion(val_outputs.view(-1), y_val_tensors.view(-1)).item()

                if val_loss < best_epoch_loss:
                    best_epoch_loss = val_loss
                    best_epoch_model = copy.deepcopy(model.state_dict())
                    early_stop_counter = 0
                else:
                    early_stop_counter += 1

                if early_stop_counter >= patience:
                    break

            if best_epoch_loss < best_loss:
                best_loss = best_epoch_loss
                if best_epoch_model is not None:
                    model.load_state_dict(best_epoch_model)
                best_model = model
                best_seq_length = seq_length

    if best_model is None:
        best_model = LSTMModel(input_size=X_train_scaled.shape[1], hidden_size=hidden_sizes[0])
        best_seq_length = seq_lengths[0]

    return best_model, scaler, best_seq_length

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('lab_data', type=str, help='Laboratory data file (.xlsx)')
    parser.add_argument('rt_data', type=str, help='Real-time data file (.xlsx)')
    parser.add_argument('-o', '--output', type=str, required=True, help='Output predictions file (.xlsx)')
    args = parser.parse_args()

    lab_df = pd.read_excel(args.lab_data)
    rt_df = pd.read_excel(args.rt_data)

    merged_df, time_col = align_data(lab_df, rt_df)

    lab_numeric_cols = lab_df.select_dtypes(include=[np.number]).columns
    lab_numeric_cols = [c for c in lab_numeric_cols if c != time_col]
    if not lab_numeric_cols:
        raise ValueError("No numeric target column found in laboratory data.")
    target_col = lab_numeric_cols[0]

    merged_df = merged_df.dropna(subset=[target_col])

    train_df, val_df, test_df = split_data(merged_df)

    features = feature_selection(train_df, target_col)
    if not features:
        raise ValueError("No features selected (all correlations <= 0.1).")

    X_train = train_df[features].values
    y_train = train_df[target_col].values
    X_val = val_df[features].values
    y_val = val_df[target_col].values
    X_test = test_df[features].values
    y_test = test_df[target_col].values

    X_train_full = np.vstack((X_train, X_val))
    y_train_full = np.concatenate((y_train, y_val))

    cv_split = get_predefined_split(X_train, X_val)

    svr_model = train_svr(X_train_full, y_train_full, cv_split)
    svr_preds = svr_model.predict(X_test)

    pls_model = train_pls(X_train_full, y_train_full, cv_split)
    pls_preds = pls_model.predict(X_test).flatten()

    lstm_model, lstm_scaler, seq_length = train_lstm(X_train, y_train, X_val, y_val)

    X_test_scaled = lstm_scaler.transform(X_test)

    if len(X_test_scaled) >= seq_length:
        X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test, seq_length)
        if len(X_test_seq) > 0:
            lstm_model.eval()
            with torch.no_grad():
                test_tensors = torch.tensor(X_test_seq, dtype=torch.float32)
                lstm_preds_seq = lstm_model(test_tensors).view(-1).numpy()

            lstm_preds = np.full(len(X_test), np.nan)
            lstm_preds[seq_length - 1:] = lstm_preds_seq
        else:
            lstm_preds = np.full(len(X_test), np.nan)
    else:
        lstm_preds = np.full(len(X_test), np.nan)

    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    valid_lstm_idx = ~np.isnan(lstm_preds)
    if np.sum(valid_lstm_idx) > 0:
        lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        lstm_rmse = np.nan

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    predictions_df = test_df[[time_col, target_col]].copy()
    predictions_df = predictions_df.rename(columns={target_col: 'True_Target'})
    predictions_df['SVR_Pred'] = svr_preds
    predictions_df['PLS_Pred'] = pls_preds
    predictions_df['LSTM_Pred'] = lstm_preds

    with pd.ExcelWriter(args.output) as writer:
        predictions_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

if __name__ == '__main__':
    main()
