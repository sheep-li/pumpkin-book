import argparse
import copy
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, PredefinedSplit
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import warnings

warnings.filterwarnings('ignore')

def detect_time_column(df):
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # Try parsing first 10 rows
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except:
            continue
    return None

def align_data(lab_df, rt_df):
    lab_time = detect_time_column(lab_df)
    rt_time = detect_time_column(rt_df)

    if not lab_time or not rt_time:
        raise ValueError("Could not detect time column in one or both datasets.")

    lab_df[lab_time] = pd.to_datetime(lab_df[lab_time])
    rt_df[rt_time] = pd.to_datetime(rt_df[rt_time])

    lab_df = lab_df.dropna(subset=[lab_time]).sort_values(by=lab_time)
    rt_df = rt_df.dropna(subset=[rt_time]).sort_values(by=rt_time)

    merged = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time,
        right_on=rt_time,
        direction='backward',
        suffixes=('', '_rt')
    )

    rt_cols_to_check = [col for col in rt_df.columns if col != rt_time]
    rt_cols_in_merged = [col + '_rt' if col in lab_df.columns else col for col in rt_cols_to_check]
    rt_cols_in_merged = [c for c in rt_cols_in_merged if c in merged.columns]

    if len(rt_cols_in_merged) > 0:
        merged = merged.dropna(subset=rt_cols_in_merged, how='all')

    return merged, lab_time

def create_sequences(X, y, seq_length):
    xs, ys = [], []
    for i in range(len(X) - seq_length + 1):
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length - 1])
    return np.array(xs), np.array(ys)

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Pipeline")
    parser.add_argument("lab_data", help="Path to laboratory data file (.xlsx)")
    parser.add_argument("rt_data", help="Path to real-time data file (.xlsx)")
    parser.add_argument("-o", "--output", required=True, help="Path to output test results (.xlsx)")
    args = parser.parse_args()

    # 1. Load Data
    lab_df = pd.read_excel(args.lab_data)
    rt_df = pd.read_excel(args.rt_data)

    # 2. Align Data
    aligned_df, time_col = align_data(lab_df, rt_df)

    # Target is assumed to be the first non-time column from lab_df
    lab_cols = [c for c in lab_df.columns if c != detect_time_column(lab_df)]
    target_col = lab_cols[0]

    # Only keep numeric
    aligned_df = aligned_df.select_dtypes(include=[np.number, 'datetime', 'datetime64'])

    # Drop rows with NaN in target
    aligned_df = aligned_df.dropna(subset=[target_col]).reset_index(drop=True)

    # Clean NaNs in features
    features = [c for c in aligned_df.columns if c != time_col and c != target_col and np.issubdtype(aligned_df[c].dtype, np.number)]
    aligned_df[features] = aligned_df[features].ffill().bfill()
    aligned_df = aligned_df.dropna(subset=features).reset_index(drop=True)

    n_samples = len(aligned_df)
    if n_samples == 0:
        raise ValueError("No data left after alignment and cleaning.")

    # 3. Split Data (70% train, 15% val, 15% test)
    train_end = int(n_samples * 0.7)
    val_end = int(n_samples * 0.85)

    train_df = aligned_df.iloc[:train_end]
    val_df = aligned_df.iloc[train_end:val_end]
    test_df = aligned_df.iloc[val_end:]

    if len(train_df) == 0 or len(val_df) == 0 or len(test_df) == 0:
         raise ValueError("Insufficient data to split into train/val/test.")

    # 4. Feature Selection (on train only)
    corr = train_df[features + [target_col]].corr()[target_col].abs()
    selected_features = corr[corr > 0.1].index.tolist()
    if target_col in selected_features:
        selected_features.remove(target_col)

    if len(selected_features) == 0:
        selected_features = features # Fallback if no feature is strongly correlated

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    # PredefinedSplit for sklearn
    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))
    test_fold = np.concatenate([-1 * np.ones(len(X_train)), np.zeros(len(X_val))])
    ps = PredefinedSplit(test_fold)

    # 5. SVR
    svr_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_param_grid = {
        'svr__C': [0.1, 1.0, 10.0],
        'svr__gamma': ['scale', 'auto', 0.1, 0.01],
        'svr__kernel': ['rbf', 'linear']
    }
    cv_strategy = ps if len(X_val) > 0 else 3
    svr_grid = GridSearchCV(svr_pipe, svr_param_grid, cv=cv_strategy, scoring='neg_root_mean_squared_error')
    svr_grid.fit(X_train_val, y_train_val)
    svr_best = svr_grid.best_estimator_
    svr_preds = svr_best.predict(X_test)
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5

    # 6. PLS
    max_components = min(len(selected_features), len(X_train_val))
    if max_components < 1: max_components = 1

    pls_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    pls_param_grid = {
        'pls__n_components': range(1, max_components + 1)
    }
    pls_grid = GridSearchCV(pls_pipe, pls_param_grid, cv=cv_strategy, scoring='neg_root_mean_squared_error')
    pls_grid.fit(X_train_val, y_train_val)
    pls_best = pls_grid.best_estimator_
    pls_preds = pls_best.predict(X_test).flatten()
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    # 7. PyTorch LSTM
    # Scale data for LSTM
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    best_lstm_rmse = float('inf')
    best_lstm_preds = None
    best_seq_len = 1

    # Grid search for LSTM
    for seq_len in [2, 3, 5]:
        if len(X_train_scaled) <= seq_len or len(X_val_scaled) <= seq_len:
            continue

        X_tr_seq, y_tr_seq = create_sequences(X_train_scaled, y_train, seq_len)
        X_va_seq, y_va_seq = create_sequences(X_val_scaled, y_val, seq_len)

        train_loader = DataLoader(TensorDataset(torch.FloatTensor(X_tr_seq), torch.FloatTensor(y_tr_seq)), batch_size=32, shuffle=True)
        val_loader = DataLoader(TensorDataset(torch.FloatTensor(X_va_seq), torch.FloatTensor(y_va_seq)), batch_size=32, shuffle=False)

        for hidden_size in [16, 32]:
            model = LSTMModel(input_size=len(selected_features), hidden_size=hidden_size)
            criterion = nn.MSELoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

            best_val_loss = float('inf')
            best_model_state = None
            patience = 10
            patience_counter = 0

            for epoch in range(100):
                model.train()
                for bx, by in train_loader:
                    optimizer.zero_grad()
                    out = model(bx)
                    loss = criterion(out.view(-1), by.view(-1))
                    loss.backward()
                    optimizer.step()

                model.eval()
                val_loss = 0
                with torch.no_grad():
                    for bx, by in val_loader:
                        out = model(bx)
                        val_loss += criterion(out.view(-1), by.view(-1)).item()
                val_loss /= len(val_loader)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_model_state = copy.deepcopy(model.state_dict())
                    patience_counter = 0
                else:
                    patience_counter += 1

                if patience_counter >= patience:
                    break

            # Evaluate on Val to pick best hyperparams
            model.load_state_dict(best_model_state)
            model.eval()
            with torch.no_grad():
                val_preds = []
                for bx, _ in val_loader:
                    val_preds.extend(model(bx).view(-1).numpy())
                val_rmse = mean_squared_error(y_va_seq, val_preds) ** 0.5

            if val_rmse < best_lstm_rmse:
                best_lstm_rmse = val_rmse

                # Inference on Test
                if len(X_test_scaled) > seq_len:
                    X_te_seq, _ = create_sequences(X_test_scaled, y_test, seq_len)
                    with torch.no_grad():
                        te_preds = model(torch.FloatTensor(X_te_seq)).view(-1).numpy()

                    # Pad
                    padded_preds = np.full(len(X_test), np.nan)
                    padded_preds[seq_len - 1:] = te_preds
                    best_lstm_preds = padded_preds
                    best_seq_len = seq_len

    if best_lstm_preds is None:
        best_lstm_preds = np.full(len(X_test), np.nan)
        lstm_rmse = np.nan
    else:
        valid_lstm_idx = ~np.isnan(best_lstm_preds)
        if valid_lstm_idx.sum() > 0:
            lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], best_lstm_preds[valid_lstm_idx]) ** 0.5
        else:
            lstm_rmse = np.nan

    # 8. Save results
    results_df = test_df[[time_col, target_col]].copy()
    results_df['SVR_Pred'] = svr_preds
    results_df['PLS_Pred'] = pls_preds
    results_df['LSTM_Pred'] = best_lstm_preds

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output) as writer:
        results_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Results saved to {args.output}")
    print(metrics_df)

if __name__ == "__main__":
    main()
