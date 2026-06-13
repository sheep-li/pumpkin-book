import argparse
import pandas as pd
import numpy as np
import copy
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
import torch.optim as optim

def find_time_column(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
    common_headers = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if any(h in str(col).lower() for h in common_headers):
            return col
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            try:
                pd.to_datetime(df[col].head(10))
                return col
            except Exception:
                pass
    raise ValueError("Could not automatically detect a time column.")

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def create_sequences(X, y, seq_length):
    xs = []
    ys = []
    for i in range(len(X) - seq_length + 1):
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length - 1])
    return np.array(xs), np.array(ys)

def main():
    parser = argparse.ArgumentParser(description="Soft Sensor Machine Learning Pipeline")
    parser.add_argument("lab_data_file", help="Path to the lab data .xlsx file")
    parser.add_argument("rt_data_file", help="Path to the real-time data .xlsx file")
    parser.add_argument("-o", "--output_file", required=True, help="Path for the output .xlsx file")
    args = parser.parse_args()

    # Load data
    lab_df = pd.read_excel(args.lab_data_file)
    rt_df = pd.read_excel(args.rt_data_file)

    # Detect time columns
    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    # Convert to datetime and drop NaT
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(by=lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(by=rt_time_col)

    # Data Alignment using merge_asof
    merged_df = pd.merge_asof(
        lab_df, rt_df,
        left_on=lab_time_col, right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Drop unmatched rows (where ALL rt columns are NaN)
    rt_cols_to_check = rt_df.columns.drop(rt_time_col)
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]

    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    # Impute missing values
    merged_df = merged_df.ffill().bfill()

    # Identify target variable (assuming the only non-time column in lab_df)
    lab_features = [c for c in lab_df.columns if c != lab_time_col]
    if len(lab_features) != 1:
        print(f"Warning: Expected 1 target variable in lab data, found {len(lab_features)}. Using {lab_features[0]}.")
    target_col = lab_features[0]

    # Chronological Split
    n_samples = len(merged_df)
    train_end = int(n_samples * 0.70)
    val_end = int(n_samples * 0.85)

    train_df = merged_df.iloc[:train_end].copy()
    val_df = merged_df.iloc[train_end:val_end].copy()
    test_df = merged_df.iloc[val_end:].copy()

    # Feature Selection on Training Set
    # Select only numeric columns from the RT data
    rt_numeric_cols = [c for c in rt_cols_in_merged if pd.api.types.is_numeric_dtype(train_df[c])]

    correlations = train_df[rt_numeric_cols].corrwith(train_df[target_col])
    selected_features = correlations[correlations.abs() > 0.1].index.tolist()
    print(f"Selected {len(selected_features)} features out of {len(rt_numeric_cols)}")

    if not selected_features:
        raise ValueError("No features selected (all correlations <= 0.1)")

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    # PredefinedSplit for Sklearn
    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))
    test_fold = np.concatenate([-1 * np.ones(len(X_train)), np.zeros(len(X_val))])
    ps = PredefinedSplit(test_fold)
    cv_strategy = ps if len(X_val) > 0 else 3 # Fallback

    # --- SVR Optimization ---
    print("Optimizing SVR...")
    svr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto', 0.1, 0.01],
        'svr__kernel': ['rbf', 'linear']
    }
    svr_grid = GridSearchCV(svr_pipeline, svr_param_grid, cv=cv_strategy, scoring='neg_root_mean_squared_error')
    svr_grid.fit(X_train_val, y_train_val)
    best_svr = svr_grid.best_estimator_
    svr_preds = best_svr.predict(X_test)
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5
    print(f"SVR Test RMSE: {svr_rmse:.4f}")

    # --- PLS Optimization ---
    print("Optimizing PLS...")
    max_components = min(len(selected_features), len(X_train_val))
    pls_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    pls_param_grid = {
        'pls__n_components': range(1, max_components + 1)
    }
    pls_grid = GridSearchCV(pls_pipeline, pls_param_grid, cv=cv_strategy, scoring='neg_root_mean_squared_error')
    pls_grid.fit(X_train_val, y_train_val)
    best_pls = pls_grid.best_estimator_
    pls_preds = best_pls.predict(X_test).flatten()
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5
    print(f"PLS Test RMSE: {pls_rmse:.4f}")

    # --- LSTM Optimization ---
    print("Optimizing LSTM...")
    seq_length = 3

    # Standardize data for LSTM
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val, seq_length)
    X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test, seq_length)

    X_train_t = torch.tensor(X_train_seq, dtype=torch.float32)
    y_train_t = torch.tensor(y_train_seq, dtype=torch.float32)
    X_val_t = torch.tensor(X_val_seq, dtype=torch.float32)
    y_val_t = torch.tensor(y_val_seq, dtype=torch.float32)
    X_test_t = torch.tensor(X_test_seq, dtype=torch.float32)
    y_test_t = torch.tensor(y_test_seq, dtype=torch.float32)

    hidden_sizes = [16, 32]
    learning_rates = [0.01, 0.001]
    best_lstm_val_loss = float('inf')
    best_lstm_model = None

    criterion = nn.MSELoss()

    for hs in hidden_sizes:
        for lr in learning_rates:
            model = LSTMModel(input_size=len(selected_features), hidden_size=hs)
            optimizer = optim.Adam(model.parameters(), lr=lr)

            patience = 10
            best_epoch_val_loss = float('inf')
            best_epoch_model = None
            epochs_no_improve = 0

            for epoch in range(100):
                model.train()
                optimizer.zero_grad()
                outputs = model(X_train_t).view(-1)
                loss = criterion(outputs, y_train_t.view(-1))
                loss.backward()
                optimizer.step()

                model.eval()
                with torch.no_grad():
                    val_outputs = model(X_val_t).view(-1)
                    val_loss = criterion(val_outputs, y_val_t.view(-1)).item()

                if val_loss < best_epoch_val_loss:
                    best_epoch_val_loss = val_loss
                    best_epoch_model = copy.deepcopy(model)
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1

                if epochs_no_improve >= patience:
                    break

            if best_epoch_val_loss < best_lstm_val_loss:
                best_lstm_val_loss = best_epoch_val_loss
                best_lstm_model = best_epoch_model

    best_lstm_model.eval()
    with torch.no_grad():
        lstm_preds_seq = best_lstm_model(X_test_t).view(-1).numpy()

    # Pad predictions to match test_df length
    lstm_preds = np.full(len(test_df), np.nan)
    lstm_preds[seq_length - 1:] = lstm_preds_seq

    valid_lstm_idx = ~np.isnan(lstm_preds)
    lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    print(f"LSTM Test RMSE: {lstm_rmse:.4f}")

    # --- Output ---
    out_df = test_df[[lab_time_col, target_col]].copy()
    out_df.rename(columns={lab_time_col: 'Timestamp', target_col: 'True_Value'}, inplace=True)
    out_df['SVR_Pred'] = svr_preds
    out_df['PLS_Pred'] = pls_preds
    out_df['LSTM_Pred'] = lstm_preds

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output_file) as writer:
        out_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Results saved to {args.output_file}")

if __name__ == '__main__':
    main()
