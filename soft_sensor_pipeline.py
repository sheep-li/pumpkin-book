import argparse
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import copy

def find_time_column(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    time_keywords = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if any(keyword in str(col).lower() for keyword in time_keywords):
            return col

    for col in df.columns:
        if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
            try:
                pd.to_datetime(df[col].head(10))
                return col
            except Exception:
                continue
    raise ValueError("Could not automatically detect a time column.")

def align_data(lab_file, rt_file):
    print("Loading data...")
    lab_df = pd.read_excel(lab_file)
    rt_df = pd.read_excel(rt_file)

    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(rt_time_col)

    print("Aligning data...")
    merged_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='backward', suffixes=('', '_rt'))

    # Drop rows where real-time data wasn't found
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]
    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    print("Imputing missing values...")
    merged_df = merged_df.ffill().bfill()

    return merged_df, lab_time_col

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
    xs, ys = [], []
    for i in range(len(data) - seq_length + 1):
        x = data[i:(i + seq_length)]
        y = target[i + seq_length - 1]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

def train_lstm(X_train, y_train, X_val, y_val, seq_length=3):
    scaler_x = StandardScaler()
    scaler_y = StandardScaler()

    X_train_scaled = scaler_x.fit_transform(X_train)
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
    X_val_scaled = scaler_x.transform(X_val)
    y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1)).flatten()

    X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train_scaled, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val_scaled, seq_length)

    X_train_tensor = torch.tensor(X_train_seq, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train_seq, dtype=torch.float32)
    X_val_tensor = torch.tensor(X_val_seq, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val_seq, dtype=torch.float32)

    train_loader = DataLoader(TensorDataset(X_train_tensor, y_train_tensor), batch_size=32, shuffle=True)

    input_size = X_train.shape[1]

    # Hyperparameter tuning logic for LSTM can be expanded here
    best_loss = float('inf')
    best_model = None

    for hidden_size in [16, 32]:
        for lr in [0.01, 0.001]:
            model = LSTMModel(input_size, hidden_size)
            criterion = nn.MSELoss()
            optimizer = optim.Adam(model.parameters(), lr=lr)

            epochs = 50
            patience = 5
            patience_counter = 0
            current_best_val_loss = float('inf')
            current_best_model_state = None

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
                    val_outputs = model(X_val_tensor)
                    val_loss = criterion(val_outputs.view(-1), y_val_tensor.view(-1)).item()

                if val_loss < current_best_val_loss:
                    current_best_val_loss = val_loss
                    current_best_model_state = copy.deepcopy(model.state_dict())
                    patience_counter = 0
                else:
                    patience_counter += 1

                if patience_counter >= patience:
                    break

            if current_best_val_loss < best_loss:
                best_loss = current_best_val_loss
                best_model = LSTMModel(input_size, hidden_size)
                best_model.load_state_dict(current_best_model_state)
                best_scaler_x = scaler_x
                best_scaler_y = scaler_y
                best_seq_length = seq_length

    return best_model, best_scaler_x, best_scaler_y, best_seq_length

def main():
    parser = argparse.ArgumentParser(description='Soft Sensor Pipeline')
    parser.add_argument('lab_data', type=str, help='Path to laboratory data file (.xlsx)')
    parser.add_argument('rt_data', type=str, help='Path to real-time data file (.xlsx)')
    parser.add_argument('-o', '--output', type=str, required=True, help='Path to output file (.xlsx)')
    args = parser.parse_args()

    # 1. Alignment
    df, time_col = align_data(args.lab_data, args.rt_data)

    # Assume target is the first numeric column from lab data (excluding time)
    lab_cols = pd.read_excel(args.lab_data).columns
    target_col = None
    for col in lab_cols:
        if col != time_col and pd.api.types.is_numeric_dtype(df[col]):
            target_col = col
            break
    if target_col is None:
        raise ValueError("Could not find a numeric target column in laboratory data.")

    print(f"Target column detected: {target_col}")

    # 2. Sequential Split
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    # 3. Feature Selection based on Correlation
    print("Performing feature selection...")
    numeric_cols = train_df.select_dtypes(include=[np.number]).columns
    feature_cols = [c for c in numeric_cols if c != target_col]

    correlations = train_df[feature_cols].apply(lambda x: x.corr(train_df[target_col]))
    selected_features = correlations[correlations.abs() > 0.1].index.tolist()

    print(f"Selected features: {selected_features}")

    if not selected_features:
        raise ValueError("No features selected (all correlations <= 0.1).")

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    # Combine train and val for GridSearchCV
    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))
    test_fold = np.concatenate([-1 * np.ones(len(X_train)), np.zeros(len(X_val))])
    ps = PredefinedSplit(test_fold)

    # 4. SVR
    print("Training SVR...")
    svr_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto']
    }
    svr_grid = GridSearchCV(svr_pipe, svr_param_grid, cv=ps, scoring='neg_mean_squared_error')
    try:
        svr_grid.fit(X_train_val, y_train_val)
    except ValueError:
        # Fallback to standard CV if PredefinedSplit fails
        svr_grid = GridSearchCV(svr_pipe, svr_param_grid, cv=3, scoring='neg_mean_squared_error')
        svr_grid.fit(X_train_val, y_train_val)

    svr_preds = svr_grid.predict(X_test)
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5

    # 5. PLS
    print("Training PLS...")
    max_components = min(len(selected_features), X_train.shape[0])
    pls_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    pls_param_grid = {
        'pls__n_components': range(1, min(10, max_components + 1))
    }
    pls_grid = GridSearchCV(pls_pipe, pls_param_grid, cv=ps, scoring='neg_mean_squared_error')
    try:
        pls_grid.fit(X_train_val, y_train_val)
    except ValueError:
        # Fallback to standard CV
        pls_grid = GridSearchCV(pls_pipe, pls_param_grid, cv=3, scoring='neg_mean_squared_error')
        pls_grid.fit(X_train_val, y_train_val)

    pls_preds = pls_grid.predict(X_test).flatten()
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    # 6. LSTM
    print("Training LSTM...")
    lstm_model, scaler_x, scaler_y, seq_length = train_lstm(X_train, y_train, X_val, y_val)

    # Evaluate LSTM on test set
    X_test_scaled = scaler_x.transform(X_test)
    X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test, seq_length)

    if len(X_test_seq) > 0:
        lstm_model.eval()
        with torch.no_grad():
            X_test_tensor = torch.tensor(X_test_seq, dtype=torch.float32)
            lstm_preds_scaled = lstm_model(X_test_tensor).numpy()
            lstm_preds = scaler_y.inverse_transform(lstm_preds_scaled).flatten()

        lstm_rmse = mean_squared_error(y_test_seq, lstm_preds) ** 0.5

        # Pad LSTM predictions to match test set length
        lstm_preds_padded = np.full(len(y_test), np.nan)
        lstm_preds_padded[seq_length - 1:] = lstm_preds
    else:
        lstm_rmse = np.nan
        lstm_preds_padded = np.full(len(y_test), np.nan)

    print(f"SVR RMSE: {svr_rmse:.4f}")
    print(f"PLS RMSE: {pls_rmse:.4f}")
    print(f"LSTM RMSE: {lstm_rmse:.4f}")

    # 7. Output Results
    print("Saving results...")

    pred_df = pd.DataFrame({
        'Timestamp': test_df[time_col].values,
        'True_Target': y_test,
        'SVR_Pred': svr_preds,
        'PLS_Pred': pls_preds,
        'LSTM_Pred': lstm_preds_padded
    })

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output) as writer:
        pred_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Results saved to {args.output}")

if __name__ == '__main__':
    main()
