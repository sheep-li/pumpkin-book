import argparse
import pandas as pd
import numpy as np
import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.metrics import mean_squared_error

def main():
    # 1. Argument parsing
    parser = argparse.ArgumentParser(description="Soft Sensor Pipeline")
    parser.add_argument('lab_data', help="Laboratory data (base)")
    parser.add_argument('rt_data', help="Real-time data")
    parser.add_argument('-o', '--output', required=True, help="Output file")
    args = parser.parse_args()

    # 2. Read data
    lab_df = pd.read_excel(args.lab_data)
    rt_df = pd.read_excel(args.rt_data)

    # 3. Time column detection
    time_cols = ['time', 'date', 'timestamp', '时间', '日期']
    def find_time_col(df):
        for col in df.columns:
            if str(col).lower() in time_cols:
                return col
        for col in df.columns:
            if df[col].dtype == 'datetime64[ns]':
                return col
        return df.columns[0] # fallback

    lab_time_col = find_time_col(lab_df)
    rt_time_col = find_time_col(rt_df)

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Drop NaT and sort
    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(by=lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(by=rt_time_col)

    # 4. Align data
    merged_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='backward', suffixes=('', '_rt'))

    rt_cols_to_check = [col for col in merged_df.columns if col.endswith('_rt')]
    if len(rt_cols_to_check) > 0:
        merged_df = merged_df.dropna(subset=rt_cols_to_check, how='all')

    lab_numeric_cols = lab_df.select_dtypes(include=[np.number]).columns
    # Target is the first numeric column that is not the time column
    target_candidates = [col for col in lab_numeric_cols if col != lab_time_col]
    target_col = target_candidates[0] if target_candidates else None

    if target_col is None:
        raise ValueError("No numeric target column found in laboratory data.")

    numeric_cols = merged_df.select_dtypes(include=[np.number]).columns
    features = [col for col in numeric_cols if col != target_col]

    merged_df = merged_df.reset_index(drop=True)

    # 5. Split Data (70/15/15)
    n = len(merged_df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = merged_df.iloc[:train_end]
    val_df = merged_df.iloc[train_end:val_end]
    test_df = merged_df.iloc[val_end:]

    train_X = train_df[features]
    train_y = train_df[target_col]
    val_X = val_df[features]
    val_y = val_df[target_col]
    test_X = test_df[features]
    test_y = test_df[target_col]

    # 6. Feature Selection (Using only training set)
    train_numeric = train_df[features + [target_col]].select_dtypes(include=[np.number])
    correlations = train_numeric.corr()[target_col].drop(target_col)
    selected_features = correlations[correlations.abs() > 0.1].index.tolist()

    if len(selected_features) == 0:
        selected_features = features

    train_X = train_df[selected_features]
    val_X = val_df[selected_features]
    test_X = test_df[selected_features]

    X_train_val = pd.concat([train_X, val_X], axis=0).reset_index(drop=True)
    y_train_val = pd.concat([train_y, val_y], axis=0).reset_index(drop=True)

    test_fold = np.zeros(len(X_train_val))
    test_fold[:len(train_X)] = -1
    test_fold[len(train_X):] = 0
    ps = PredefinedSplit(test_fold)
    cv = ps if len(val_X) > 0 else 3

    # 7. Model Training & Tuning
    # SVR
    svr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto']
    }
    svr_grid = GridSearchCV(svr_pipeline, svr_param_grid, cv=cv, scoring='neg_mean_squared_error')
    svr_grid.fit(X_train_val, y_train_val)
    svr_preds = svr_grid.predict(test_X)
    svr_rmse = mean_squared_error(test_y, svr_preds) ** 0.5

    # PLS
    n_samples, n_features = train_X.shape
    max_components = min(n_features, n_samples)
    pls_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    pls_param_grid = {
        'pls__n_components': range(1, min(max_components, 10) + 1)
    }
    pls_grid = GridSearchCV(pls_pipeline, pls_param_grid, cv=cv, scoring='neg_mean_squared_error')
    pls_grid.fit(X_train_val, y_train_val)
    pls_preds = pls_grid.predict(test_X).flatten()
    pls_rmse = mean_squared_error(test_y, pls_preds) ** 0.5

    # LSTM
    seq_length = 3
    if len(train_X) < seq_length or len(val_X) < seq_length or len(test_X) < seq_length:
        seq_length = min(len(train_X), len(val_X), len(test_X))
        if seq_length == 0:
            seq_length = 1

    def create_sequences(X, y, seq_length):
        xs, ys = [], []
        for i in range(len(X) - seq_length + 1):
            xs.append(X.iloc[i:i+seq_length].values)
            ys.append(y.iloc[i+seq_length-1])
        return np.array(xs), np.array(ys)

    scaler = StandardScaler()
    scaler.fit(X_train_val)

    X_train_scaled = scaler.transform(train_X)
    X_val_scaled = scaler.transform(val_X)
    X_test_scaled = scaler.transform(test_X)

    X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=selected_features)
    X_val_scaled_df = pd.DataFrame(X_val_scaled, columns=selected_features)
    X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=selected_features)

    # Need to reset target index for sequences
    y_train_reset = train_y.reset_index(drop=True)
    y_val_reset = val_y.reset_index(drop=True)
    y_test_reset = test_y.reset_index(drop=True)

    X_train_seq, y_train_seq = create_sequences(X_train_scaled_df, y_train_reset, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val_scaled_df, y_val_reset, seq_length)
    X_test_seq, y_test_seq = create_sequences(X_test_scaled_df, y_test_reset, seq_length)

    train_dataset = TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32), torch.tensor(y_train_seq, dtype=torch.float32))
    val_dataset = TensorDataset(torch.tensor(X_val_seq, dtype=torch.float32), torch.tensor(y_val_seq, dtype=torch.float32))
    test_dataset = TensorDataset(torch.tensor(X_test_seq, dtype=torch.float32), torch.tensor(y_test_seq, dtype=torch.float32))

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

    class LSTMModel(nn.Module):
        def __init__(self, input_size, hidden_size):
            super(LSTMModel, self).__init__()
            self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
            self.fc = nn.Linear(hidden_size, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            out = self.fc(out[:, -1, :])
            return out

    input_size = len(selected_features)
    hidden_size = 32
    model = LSTMModel(input_size, hidden_size)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    best_val_loss = float('inf')
    best_model_state = None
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
        val_loss = 0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                outputs = model(batch_X)
                loss = criterion(outputs.view(-1), batch_y.view(-1))
                val_loss += loss.item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    if best_model_state:
        model.load_state_dict(best_model_state)

    model.eval()
    lstm_preds_seq = []
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            outputs = model(batch_X)
            lstm_preds_seq.extend(outputs.view(-1).numpy())

    lstm_preds = np.full(len(test_X), np.nan)
    if len(lstm_preds_seq) > 0:
        lstm_preds[seq_length - 1:] = lstm_preds_seq

    valid_lstm_idx = ~np.isnan(lstm_preds)
    if valid_lstm_idx.sum() > 0:
        lstm_rmse = mean_squared_error(test_y[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        lstm_rmse = np.nan

    # 8. Output results
    predictions_df = pd.DataFrame({
        'Timestamp': test_df[lab_time_col].values,
        'True_Value': test_y.values,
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

if __name__ == "__main__":
    main()
