import argparse
import pandas as pd
import numpy as pd_np
import numpy as np
import copy
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV, PredefinedSplit
import torch
import torch.nn as nn
import torch.optim as optim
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
        if df[col].dtype.kind in 'iufc':
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except:
            pass
    raise ValueError("Could not detect time column.")

def align_data(lab_df, rt_df):
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(rt_time_col)

    # Identify rt columns to check for na
    rt_cols = [c for c in rt_df.columns if c != rt_time_col]

    merged_df = pd.merge_asof(
        lab_df, rt_df,
        left_on=lab_time_col, right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    rt_cols_to_check = [c + '_rt' if c in lab_df.columns and c != rt_time_col else c for c in rt_cols]
    # Filter only columns that actually exist in the merged dataframe (merge_asof might drop them if identical names and no suffix provided but here we provided suffix)
    rt_cols_to_check = [c for c in rt_cols_to_check if c in merged_df.columns]

    if len(rt_cols_to_check) > 0:
        merged_df = merged_df.dropna(subset=rt_cols_to_check, how='all')

    return merged_df, lab_time_col

def create_lstm_sequences(X, y, seq_length):
    xs = []
    ys = []
    for i in range(len(X) - seq_length + 1):
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length - 1])
    return np.array(xs), np.array(ys)

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def train_lstm(X_train, y_train, X_val, y_val, X_test, y_test, params):
    best_model_state = None
    best_val_loss = float('inf')
    best_params = None

    input_size = X_train.shape[1]

    for seq_length in params['seq_length']:
        for hidden_size in params['hidden_size']:
            for lr in params['lr']:
                X_train_seq, y_train_seq = create_lstm_sequences(X_train, y_train, seq_length)
                X_val_seq, y_val_seq = create_lstm_sequences(X_val, y_val, seq_length)

                if len(X_train_seq) == 0 or len(X_val_seq) == 0:
                    continue

                train_dataset = TensorDataset(torch.Tensor(X_train_seq), torch.Tensor(y_train_seq))
                train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)

                model = LSTMModel(input_size, hidden_size)
                criterion = nn.MSELoss()
                optimizer = optim.Adam(model.parameters(), lr=lr)

                epochs = 50
                patience = 5
                patience_counter = 0

                best_local_val_loss = float('inf')
                best_local_model_state = None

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
                        val_outputs = model(torch.Tensor(X_val_seq))
                        val_loss = criterion(val_outputs.view(-1), torch.Tensor(y_val_seq).view(-1)).item()

                    if val_loss < best_local_val_loss:
                        best_local_val_loss = val_loss
                        best_local_model_state = copy.deepcopy(model.state_dict())
                        patience_counter = 0
                    else:
                        patience_counter += 1

                    if patience_counter >= patience:
                        break

                if best_local_val_loss < best_val_loss:
                    best_val_loss = best_local_val_loss
                    best_model_state = best_local_model_state
                    best_params = {'seq_length': seq_length, 'hidden_size': hidden_size, 'lr': lr}

    # Final evaluation on test set
    if best_params is None:
        return np.full(len(y_test), np.nan), np.nan

    seq_length = best_params['seq_length']
    model = LSTMModel(input_size, best_params['hidden_size'])
    model.load_state_dict(best_model_state)
    model.eval()

    # We need predictions aligned with y_test. Since seq_length consumes the first (seq_length-1) samples,
    # we can prepend (seq_length-1) samples from validation set to test set to get full test predictions,
    # or just pad with NaNs. Let's pad with NaNs as required.
    X_test_seq, y_test_seq = create_lstm_sequences(X_test, y_test, seq_length)
    if len(X_test_seq) > 0:
        with torch.no_grad():
            test_preds_seq = model(torch.Tensor(X_test_seq)).view(-1).numpy()
    else:
        test_preds_seq = np.array([])

    test_preds = np.full(len(y_test), np.nan)
    if len(test_preds_seq) > 0:
        test_preds[seq_length - 1:] = test_preds_seq

    return test_preds, best_params

def main():
    parser = argparse.ArgumentParser(description="Soft Sensor Pipeline")
    parser.add_argument("lab_data_file", help="Path to laboratory data Excel file")
    parser.add_argument("rt_data_file", help="Path to real-time data Excel file")
    parser.add_argument("-o", "--output", dest="output_file", default="output.xlsx", help="Output Excel file path")
    args = parser.parse_args()

    # Load data
    lab_df = pd.read_excel(args.lab_data_file)
    rt_df = pd.read_excel(args.rt_data_file)

    # Align data
    merged_df, time_col = align_data(lab_df, rt_df)

    # We assume the first numeric column from lab_df (excluding time) is the target
    lab_numeric_cols = lab_df.select_dtypes(include=[np.number]).columns
    target_col = [c for c in lab_numeric_cols if c != time_col][0]

    # Data Split (70% train, 15% validation, 15% test) sequentially
    n = len(merged_df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = merged_df.iloc[:train_end]
    val_df = merged_df.iloc[train_end:val_end]
    test_df = merged_df.iloc[val_end:]

    # Feature Selection (only on training set)
    # numeric columns only
    train_numeric = train_df.select_dtypes(include=[np.number])
    correlations = train_numeric.corrwith(train_numeric[target_col]).abs()
    selected_features = correlations[correlations > 0.1].index.tolist()

    # Remove target from features
    if target_col in selected_features:
        selected_features.remove(target_col)

    if time_col in selected_features:
        selected_features.remove(time_col)

    # Prepare data arrays
    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values
    test_times = test_df[time_col].values

    # Create combined train_val for PredefinedSplit
    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))
    test_fold = np.concatenate((np.full(len(X_train), -1), np.zeros(len(X_val))))
    ps = PredefinedSplit(test_fold)

    # If validation set is empty, fallback to 3-fold CV
    cv_strategy = ps if len(X_val) > 0 else 3

    # SVR Model
    svr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_param_grid = {
        'svr__C': [0.1, 1.0, 10.0],
        'svr__gamma': ['scale', 'auto']
    }
    svr_grid = GridSearchCV(svr_pipeline, svr_param_grid, cv=cv_strategy, scoring='neg_mean_squared_error')
    svr_grid.fit(X_train_val, y_train_val)
    svr_preds = svr_grid.predict(X_test)

    # PLS Model
    n_samples = len(X_train_val)
    n_features = len(selected_features)
    max_components = max(1, min(n_features, n_samples))

    pls_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    pls_param_grid = {
        'pls__n_components': range(1, max_components + 1)
    }
    pls_grid = GridSearchCV(pls_pipeline, pls_param_grid, cv=cv_strategy, scoring='neg_mean_squared_error')
    pls_grid.fit(X_train_val, y_train_val)
    pls_preds = pls_grid.predict(X_test).flatten()

    # Standardize data for LSTM
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # PyTorch LSTM Model
    lstm_params = {
        'seq_length': [3, 5],
        'hidden_size': [16, 32],
        'lr': [0.01, 0.001]
    }
    lstm_preds, best_lstm_params = train_lstm(X_train_scaled, y_train, X_val_scaled, y_val, X_test_scaled, y_test, lstm_params)

    # Metrics calculation
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    valid_lstm_idx = ~np.isnan(lstm_preds)
    if valid_lstm_idx.sum() > 0:
        lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        lstm_rmse = np.nan

    # Output to Excel
    predictions_df = pd.DataFrame({
        'Timestamp': test_times,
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

    print(f"Pipeline executed successfully. Results saved to {args.output_file}")

if __name__ == '__main__':
    main()
