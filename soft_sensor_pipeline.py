import argparse
import pandas as pd
import numpy as np
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV, PredefinedSplit, KFold
from torch.utils.data import TensorDataset, DataLoader

def detect_time_col(df):
    time_keywords = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in time_keywords:
            return col

    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except Exception:
            pass
    raise ValueError("Could not automatically detect time column.")

def main():
    parser = argparse.ArgumentParser(description="Soft Sensor Pipeline")
    parser.add_argument('lab_data', type=str, help='Path to laboratory data file (xlsx)')
    parser.add_argument('rt_data', type=str, help='Path to real-time data file (xlsx)')
    parser.add_argument('-o', '--output', type=str, required=True, help='Path to output file (xlsx)')
    args = parser.parse_args()

    # Load data
    lab_df = pd.read_excel(args.lab_data)
    rt_df = pd.read_excel(args.rt_data)

    # Detect time columns
    lab_time = detect_time_col(lab_df)
    rt_time = detect_time_col(rt_df)

    # Parse to datetime
    lab_df[lab_time] = pd.to_datetime(lab_df[lab_time])
    rt_df[rt_time] = pd.to_datetime(rt_df[rt_time])

    # Drop missing timestamps and sort
    lab_df = lab_df.dropna(subset=[lab_time]).sort_values(lab_time)
    rt_df = rt_df.dropna(subset=[rt_time]).sort_values(rt_time)

    # Find target column in lab data
    target_col = None
    for col in lab_df.columns:
        if col != lab_time and pd.api.types.is_numeric_dtype(lab_df[col]):
            target_col = col
            break

    if target_col is None:
        raise ValueError("Could not find a numeric target column in laboratory data.")

    # Align data
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time,
        right_on=rt_time,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Drop rows where we couldn't match any RT data
    rt_cols = [c for c in rt_df.columns if c != rt_time]
    rt_cols_to_check = [c + '_rt' if c in lab_df.columns else c for c in rt_cols]
    if len(rt_cols_to_check) > 0:
        merged_df = merged_df.dropna(subset=rt_cols_to_check, how='all')

    # Data splitting
    n = len(merged_df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = merged_df.iloc[:train_end].copy()
    val_df = merged_df.iloc[train_end:val_end].copy()
    test_df = merged_df.iloc[val_end:].copy()

    # Feature selection on train set
    numeric_train = train_df.select_dtypes(include=[np.number])
    correlations = numeric_train.corr()[target_col].drop(target_col, errors='ignore')
    selected_features = correlations[correlations.abs() > 0.1].index.tolist()

    if len(selected_features) == 0:
        selected_features = correlations.index.tolist()

    # Prepare data for modeling
    X_train = train_df[selected_features]
    y_train = train_df[target_col]
    X_val = val_df[selected_features]
    y_val = val_df[target_col]
    X_test = test_df[selected_features]
    y_test = test_df[target_col]

    # Handle missing values by forward/backward filling before models
    X_train = X_train.ffill().bfill().fillna(0)
    X_val = X_val.ffill().bfill().fillna(0)
    X_test = X_test.ffill().bfill().fillna(0)
    y_train = y_train.ffill().bfill().fillna(0)
    y_val = y_val.ffill().bfill().fillna(0)
    y_test = y_test.ffill().bfill().fillna(0)

    results = test_df[[lab_time, target_col]].copy()
    results.rename(columns={target_col: 'True_Value'}, inplace=True)
    metrics = []

    # Combine train and val for GridSearchCV
    X_combined = pd.concat([X_train, X_val])
    y_combined = pd.concat([y_train, y_val])
    test_fold = [-1] * len(X_train) + [0] * len(X_val)
    ps = PredefinedSplit(test_fold)
    cv = ps if len(X_val) > 0 else KFold(n_splits=3)

    # 1. SVR
    svr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__epsilon': [0.01, 0.1, 0.5]
    }
    svr_grid = GridSearchCV(svr_pipeline, svr_param_grid, cv=cv, scoring='neg_mean_squared_error')
    svr_grid.fit(X_combined, y_combined)
    svr_preds = svr_grid.predict(X_test)
    results['SVR_Pred'] = svr_preds
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5
    metrics.append({'Model': 'SVR', 'Test RMSE': svr_rmse})

    # 2. PLS
    max_comp = min(X_combined.shape[1], X_combined.shape[0])
    pls_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    pls_param_grid = {
        'pls__n_components': list(range(1, max_comp + 1)) if max_comp >= 1 else [1]
    }
    pls_grid = GridSearchCV(pls_pipeline, pls_param_grid, cv=cv, scoring='neg_mean_squared_error')
    pls_grid.fit(X_combined, y_combined)
    pls_preds = pls_grid.predict(X_test).flatten()
    results['PLS_Pred'] = pls_preds
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5
    metrics.append({'Model': 'PLS', 'Test RMSE': pls_rmse})

    # 3. PyTorch LSTM
    scaler = StandardScaler()
    scaler.fit(X_train)
    X_train_scaled = pd.DataFrame(scaler.transform(X_train), columns=X_train.columns)
    X_val_scaled = pd.DataFrame(scaler.transform(X_val), columns=X_val.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

    lstm_param_grid = {
        'seq_length': [2, 3],
        'hidden_size': [16, 32],
        'lr': [0.01, 0.001]
    }

    class SimpleLSTM(nn.Module):
        def __init__(self, input_size, hidden_size):
            super(SimpleLSTM, self).__init__()
            self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
            self.fc = nn.Linear(hidden_size, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            out = self.fc(out[:, -1, :])
            return out

    def create_sequences(X, y, seq_length):
        xs, ys = [], []
        for i in range(len(X) - seq_length + 1):
            xs.append(X.iloc[i:(i + seq_length)].values)
            ys.append(y.iloc[i + seq_length - 1])
        return np.array(xs), np.array(ys)

    best_loss = float('inf')
    best_model_state = None
    best_params = None
    best_seq_length = lstm_param_grid['seq_length'][0]

    for seq_length in lstm_param_grid['seq_length']:
        if len(X_train_scaled) < seq_length or len(X_val_scaled) < seq_length:
            continue

        X_tr_seq, y_tr_seq = create_sequences(X_train_scaled, y_train, seq_length)
        X_v_seq, y_v_seq = create_sequences(X_val_scaled, y_val, seq_length)

        tr_data = TensorDataset(torch.tensor(X_tr_seq, dtype=torch.float32), torch.tensor(y_tr_seq, dtype=torch.float32))
        v_data = TensorDataset(torch.tensor(X_v_seq, dtype=torch.float32), torch.tensor(y_v_seq, dtype=torch.float32))

        tr_loader = DataLoader(tr_data, batch_size=32, shuffle=False)
        v_loader = DataLoader(v_data, batch_size=32, shuffle=False)

        input_size = X_tr_seq.shape[2]

        for hidden_size in lstm_param_grid['hidden_size']:
            for lr in lstm_param_grid['lr']:
                model = SimpleLSTM(input_size, hidden_size)
                criterion = nn.MSELoss()
                optimizer = optim.Adam(model.parameters(), lr=lr)

                patience, patience_counter = 5, 0
                best_val_loss_inner = float('inf')
                best_inner_state = None

                for epoch in range(100):
                    model.train()
                    for b_X, b_y in tr_loader:
                        optimizer.zero_grad()
                        outputs = model(b_X)
                        loss = criterion(outputs.view(-1), b_y.view(-1))
                        loss.backward()
                        optimizer.step()

                    model.eval()
                    val_loss = 0.0
                    with torch.no_grad():
                        for b_X, b_y in v_loader:
                            outputs = model(b_X)
                            loss = criterion(outputs.view(-1), b_y.view(-1))
                            val_loss += loss.item() * b_X.size(0)

                    if len(v_loader.dataset) > 0:
                        val_loss /= len(v_loader.dataset)

                    if val_loss < best_val_loss_inner:
                        best_val_loss_inner = val_loss
                        best_inner_state = copy.deepcopy(model.state_dict())
                        patience_counter = 0
                    else:
                        patience_counter += 1

                    if patience_counter >= patience:
                        break

                if best_val_loss_inner < best_loss:
                    best_loss = best_val_loss_inner
                    best_model_state = copy.deepcopy(best_inner_state)
                    best_params = {'hidden_size': hidden_size, 'lr': lr}
                    best_seq_length = seq_length

    # Evaluate best LSTM model
    lstm_preds = np.full(len(X_test), np.nan)
    if best_model_state is not None:
        best_model = SimpleLSTM(X_train_scaled.shape[1], best_params['hidden_size'])
        best_model.load_state_dict(best_model_state)
        best_model.eval()

        if len(X_test_scaled) >= best_seq_length:
            X_te_seq, _ = create_sequences(X_test_scaled, y_test, best_seq_length)
            with torch.no_grad():
                out = best_model(torch.tensor(X_te_seq, dtype=torch.float32))
                preds = out.view(-1).numpy()

            # Pad predictions with NaNs to match original test set length
            lstm_preds[(best_seq_length - 1):] = preds

            valid_idx = ~np.isnan(lstm_preds)
            if valid_idx.sum() > 0:
                lstm_rmse = mean_squared_error(y_test.values[valid_idx], lstm_preds[valid_idx]) ** 0.5
            else:
                lstm_rmse = np.nan
        else:
            lstm_rmse = np.nan
    else:
        lstm_rmse = np.nan

    results['LSTM_Pred'] = lstm_preds
    metrics.append({'Model': 'LSTM', 'Test RMSE': lstm_rmse})

    # Save to Excel
    with pd.ExcelWriter(args.output) as writer:
        results.to_excel(writer, sheet_name='Predictions', index=False)
        pd.DataFrame(metrics).to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Pipeline finished successfully. Results saved to {args.output}")

if __name__ == '__main__':
    main()
