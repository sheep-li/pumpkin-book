import argparse
import pandas as pd
import numpy as np
import warnings
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import copy

warnings.filterwarnings("ignore")

def find_time_column(df):
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # Try parsing the first 10 rows
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except:
            pass
    raise ValueError("Could not automatically detect a time column.")

def main():
    parser = argparse.ArgumentParser(description="Soft Sensor Machine Learning Pipeline")
    parser.add_argument("lab_data", help="Path to laboratory data file (.xlsx)")
    parser.add_argument("rt_data", help="Path to real-time data file (.xlsx)")
    parser.add_argument("-o", "--output", required=True, help="Path to output results file (.xlsx)")
    args = parser.parse_args()

    # Load data
    lab_df = pd.read_excel(args.lab_data)
    rt_df = pd.read_excel(args.rt_data)

    # Find time columns
    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    # Drop NaNs in time columns
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Convert to datetime if not already
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort by time
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Determine target column (assume first numeric column in lab_data excluding time)
    lab_numeric_cols = lab_df.select_dtypes(include=[np.number]).columns.tolist()
    if not lab_numeric_cols:
        raise ValueError("No numeric target columns found in lab data.")
    target_col = lab_numeric_cols[0] # Just pick the first numeric one

    # Keep only time and target in lab data
    lab_df = lab_df[[lab_time_col, target_col]]

    # Align data
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    rt_cols_to_check = [c for c in merged_df.columns if c not in [lab_time_col, target_col]]

    merged_df = merged_df.dropna(subset=rt_cols_to_check, how='all').reset_index(drop=True)

    # Drop any remaining NaNs in target
    merged_df = merged_df.dropna(subset=[target_col]).reset_index(drop=True)

    # Optional: Fill missing features using ffill and bfill
    merged_df[rt_cols_to_check] = merged_df[rt_cols_to_check].ffill().bfill()

    # Time-series split (70/15/15)
    n = len(merged_df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = merged_df.iloc[:train_end]
    val_df = merged_df.iloc[train_end:val_end]
    test_df = merged_df.iloc[val_end:]

    # Feature selection on train set
    train_numeric = train_df[rt_cols_to_check].select_dtypes(include=[np.number])
    correlations = train_numeric.corrwith(train_df[target_col])
    selected_features = correlations[correlations.abs() > 0.1].index.tolist()

    if not selected_features:
        print("No features with absolute correlation > 0.1. Using top 5 features.")
        selected_features = correlations.abs().nlargest(5).index.tolist()

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    # Combine train and val for GridSearchCV with PredefinedSplit
    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))
    test_fold = np.concatenate([-1 * np.ones(len(X_train)), np.zeros(len(X_val))])
    ps = PredefinedSplit(test_fold)

    # 1. SVR
    print("Training SVR...")
    svr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_param_grid = {
        'svr__C': [0.1, 1.0, 10.0],
        'svr__gamma': ['scale', 'auto', 0.1, 1.0]
    }
    svr_grid = GridSearchCV(svr_pipeline, svr_param_grid, cv=ps, scoring='neg_mean_squared_error')
    svr_grid.fit(X_train_val, y_train_val)
    svr_best = svr_grid.best_estimator_
    svr_preds = svr_best.predict(X_test)
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5
    print(f"SVR Test RMSE: {svr_rmse:.4f}")

    # 2. PLS
    print("Training PLS...")
    max_components = max(1, min(len(selected_features), len(X_train)))
    pls_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    pls_param_grid = {
        'pls__n_components': range(1, max_components + 1)
    }
    pls_grid = GridSearchCV(pls_pipeline, pls_param_grid, cv=ps, scoring='neg_mean_squared_error')
    pls_grid.fit(X_train_val, y_train_val)
    pls_best = pls_grid.best_estimator_
    pls_preds = pls_best.predict(X_test).flatten()
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5
    print(f"PLS Test RMSE: {pls_rmse:.4f}")

    # 3. PyTorch LSTM
    print("Training LSTM...")
    # Scale data for LSTM
    scaler_lstm = StandardScaler()
    X_train_lstm = scaler_lstm.fit_transform(X_train)
    X_val_lstm = scaler_lstm.transform(X_val)
    X_test_lstm = scaler_lstm.transform(X_test)

    # Grid search variables for LSTM
    seq_lengths = [3, 5]
    hidden_sizes = [16, 32]
    learning_rates = [0.01, 0.001]

    best_lstm_val_loss = float('inf')
    best_lstm_model = None
    best_seq_length = 3

    class LSTMModel(nn.Module):
        def __init__(self, input_size, hidden_size):
            super(LSTMModel, self).__init__()
            self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
            self.fc = nn.Linear(hidden_size, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            out = self.fc(out[:, -1, :])
            return out

    def create_sequences(X, y, seq_length):
        xs, ys = [], []
        for i in range(len(X) - seq_length + 1):
            xs.append(X[i:(i + seq_length)])
            ys.append(y[i + seq_length - 1])
        return np.array(xs), np.array(ys)

    for seq_len in seq_lengths:
        if len(X_train_lstm) < seq_len or len(X_val_lstm) < seq_len:
            continue

        X_tr_seq, y_tr_seq = create_sequences(X_train_lstm, y_train, seq_len)
        X_va_seq, y_va_seq = create_sequences(X_val_lstm, y_val, seq_len)

        train_dataset = TensorDataset(torch.tensor(X_tr_seq, dtype=torch.float32), torch.tensor(y_tr_seq, dtype=torch.float32))
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

        X_va_t = torch.tensor(X_va_seq, dtype=torch.float32)
        y_va_t = torch.tensor(y_va_seq, dtype=torch.float32)

        for hs in hidden_sizes:
            for lr in learning_rates:
                model = LSTMModel(input_size=len(selected_features), hidden_size=hs)
                criterion = nn.MSELoss()
                optimizer = torch.optim.Adam(model.parameters(), lr=lr)

                # Training loop with early stopping
                epochs = 100
                patience = 10
                best_val_loss_current = float('inf')
                patience_counter = 0
                best_model_state_current = None

                for epoch in range(epochs):
                    model.train()
                    for batch_x, batch_y in train_loader:
                        optimizer.zero_grad()
                        outputs = model(batch_x)
                        loss = criterion(outputs.view(-1), batch_y.view(-1))
                        loss.backward()
                        optimizer.step()

                    # Validation
                    model.eval()
                    with torch.no_grad():
                        val_outputs = model(X_va_t)
                        val_loss = criterion(val_outputs.view(-1), y_va_t.view(-1)).item()

                    if val_loss < best_val_loss_current:
                        best_val_loss_current = val_loss
                        best_model_state_current = copy.deepcopy(model.state_dict())
                        patience_counter = 0
                    else:
                        patience_counter += 1

                    if patience_counter >= patience:
                        break

                if best_val_loss_current < best_lstm_val_loss:
                    best_lstm_val_loss = best_val_loss_current
                    model.load_state_dict(best_model_state_current)
                    best_lstm_model = copy.deepcopy(model)
                    best_seq_length = seq_len

    if best_lstm_model is not None:
        best_lstm_model.eval()
        X_te_seq, y_te_seq = create_sequences(X_test_lstm, y_test, best_seq_length)
        if len(X_te_seq) > 0:
            X_te_t = torch.tensor(X_te_seq, dtype=torch.float32)
            with torch.no_grad():
                lstm_preds_seq = best_lstm_model(X_te_t).view(-1).numpy()

            # Pad predictions
            padding = np.full(best_seq_length - 1, np.nan)
            lstm_preds = np.concatenate((padding, lstm_preds_seq))

            # Calculate RMSE ignoring NaNs
            valid_lstm_idx = ~np.isnan(lstm_preds)
            if valid_lstm_idx.sum() > 0:
                lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
                print(f"LSTM Test RMSE: {lstm_rmse:.4f}")
            else:
                lstm_rmse = np.nan
                print("LSTM predictions are all NaN on test set.")
        else:
            lstm_preds = np.full(len(y_test), np.nan)
            lstm_rmse = np.nan
            print("Not enough test data for LSTM sequences.")
    else:
        lstm_preds = np.full(len(y_test), np.nan)
        lstm_rmse = np.nan
        print("LSTM failed to train.")

    # Prepare output dataframe
    results_df = test_df.copy().reset_index(drop=True)
    results_df['SVR_Pred'] = svr_preds
    results_df['PLS_Pred'] = pls_preds
    results_df['LSTM_Pred'] = lstm_preds

    # Save to Excel
    with pd.ExcelWriter(args.output, engine='openpyxl') as writer:
        results_df.to_excel(writer, sheet_name='Test_Predictions', index=False)
        metrics_df = pd.DataFrame({
            'Model': ['SVR', 'PLS', 'LSTM'],
            'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
        })
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Results successfully saved to {args.output}")

if __name__ == "__main__":
    main()
