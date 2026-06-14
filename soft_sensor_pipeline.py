import argparse
import pandas as pd
import numpy as np
import copy
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import PredefinedSplit, GridSearchCV
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import warnings

warnings.filterwarnings('ignore')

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
    xs, ys = [], []
    for i in range(len(X) - seq_length + 1):
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length - 1])
    return np.array(xs), np.array(ys)

def train_eval_lstm(X_train, y_train, X_val, y_val, params):
    seq_length = params['seq_length']

    # Needs sequence length minimum check
    if len(X_train) < seq_length or len(X_val) < seq_length:
        return float('inf'), None

    X_train_seq, y_train_seq = create_sequences(X_train, y_train, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val, y_val, seq_length)

    X_train_tensor = torch.tensor(X_train_seq, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train_seq, dtype=torch.float32).view(-1, 1)
    X_val_tensor = torch.tensor(X_val_seq, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val_seq, dtype=torch.float32).view(-1, 1)

    train_loader = DataLoader(TensorDataset(X_train_tensor, y_train_tensor), batch_size=params['batch_size'], shuffle=True)

    model = LSTMModel(input_size=X_train.shape[1], hidden_size=params['hidden_size'])
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=params['lr'])

    best_val_loss = float('inf')
    best_model_state = None

    for epoch in range(params['epochs']):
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

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_model_state)
    return best_val_loss, model

def main(lab_file, rt_file, output_file):
    # 1. Load Data
    print("Loading data...")
    lab_df = pd.read_excel(lab_file)
    rt_df = pd.read_excel(rt_file)

    # Detect time columns (basic heuristics or rely on first datetime-like col)
    lab_time_col = None
    for col in lab_df.columns:
        if pd.api.types.is_datetime64_any_dtype(lab_df[col]) or any(kw in col.lower() for kw in ['time', 'date', 'timestamp', '时间', '日期']):
            lab_time_col = col
            break

    rt_time_col = None
    for col in rt_df.columns:
        if pd.api.types.is_datetime64_any_dtype(rt_df[col]) or any(kw in col.lower() for kw in ['time', 'date', 'timestamp', '时间', '日期']):
            rt_time_col = col
            break

    if not lab_time_col: lab_time_col = lab_df.columns[0]
    if not rt_time_col: rt_time_col = rt_df.columns[0]

    # Convert to datetime and drop NaT
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(by=lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(by=rt_time_col)

    # 2. Align Data (lab base, rt backward)
    print("Aligning data...")
    # Drop target in rt_df if it exists to avoid conflicts, assuming target is strictly from lab
    target_col = lab_df.columns[1] if lab_time_col == lab_df.columns[0] else lab_df.columns[0]

    merged_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='backward', suffixes=('', '_rt'))

    # Handle dropped missing RT data appropriately. Get RT cols.
    rt_cols_to_check = rt_df.columns.drop(rt_time_col)
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]
    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')
    merged_df = merged_df.ffill().bfill() # Handle internal missing

    # 3. Data Splitting (70% train, 15% val, 15% test) - Sequential
    print("Splitting data...")
    n = len(merged_df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = merged_df.iloc[:train_end]
    val_df = merged_df.iloc[train_end:val_end]
    test_df = merged_df.iloc[val_end:]

    # 4. Feature Selection (Pearson correlation on train set only)
    print("Selecting features...")
    numeric_train = train_df.select_dtypes(include=[np.number])
    if target_col not in numeric_train.columns:
        raise ValueError("Target column is not numeric.")

    correlations = numeric_train.corr()[target_col].abs()
    selected_features = correlations[correlations > 0.1].index.tolist()
    if target_col in selected_features:
        selected_features.remove(target_col)

    print(f"Selected {len(selected_features)} features.")

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    # Preprocessing
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # Combine Train & Val for GridSearchCV for Sklearn models
    X_cv = np.vstack((X_train_scaled, X_val_scaled))
    y_cv = np.concatenate((y_train, y_val))
    test_fold = np.concatenate([-1 * np.ones(len(X_train_scaled)), np.zeros(len(X_val_scaled))])
    ps = PredefinedSplit(test_fold)
    # Fallback to standard CV if predefined split is empty (e.g., small dataset)
    cv = ps if len(X_val_scaled) > 0 else 3

    metrics = {}
    predictions = pd.DataFrame({
        'Timestamp': test_df[lab_time_col].values,
        'True_Value': y_test
    })

    # 5. Model: SVR
    print("Training SVR...")
    svr_params = {'C': [0.1, 1, 10], 'gamma': ['scale', 'auto'], 'kernel': ['rbf']}
    svr = GridSearchCV(SVR(), svr_params, cv=cv, scoring='neg_mean_squared_error')
    svr.fit(X_cv, y_cv)
    svr_preds = svr.predict(X_test_scaled)
    predictions['SVR_Pred'] = svr_preds
    metrics['SVR_RMSE'] = mean_squared_error(y_test, svr_preds) ** 0.5

    # 6. Model: PLS
    print("Training PLS...")
    n_features = X_train_scaled.shape[1]
    n_samples = X_cv.shape[0]
    max_comp = min(n_features, n_samples)
    pls_params = {'n_components': list(range(1, max_comp + 1))}
    pls = GridSearchCV(PLSRegression(), pls_params, cv=cv, scoring='neg_mean_squared_error')
    pls.fit(X_cv, y_cv)
    pls_preds = pls.predict(X_test_scaled).flatten()
    predictions['PLS_Pred'] = pls_preds
    metrics['PLS_RMSE'] = mean_squared_error(y_test, pls_preds) ** 0.5

    # 7. Model: LSTM
    print("Training LSTM...")
    lstm_grid = [
        {'seq_length': 3, 'hidden_size': 32, 'lr': 0.01, 'batch_size': 16, 'epochs': 50},
        {'seq_length': 5, 'hidden_size': 64, 'lr': 0.001, 'batch_size': 32, 'epochs': 50}
    ]

    best_lstm_loss = float('inf')
    best_lstm_model = None
    best_seq_length = 3

    for params in lstm_grid:
        val_loss, model = train_eval_lstm(X_train_scaled, y_train, X_val_scaled, y_val, params)
        if val_loss < best_lstm_loss:
            best_lstm_loss = val_loss
            best_lstm_model = model
            best_seq_length = params['seq_length']

    if best_lstm_model is not None:
        X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test, best_seq_length)
        if len(X_test_seq) > 0:
            X_test_tensor = torch.tensor(X_test_seq, dtype=torch.float32)
            best_lstm_model.eval()
            with torch.no_grad():
                lstm_preds_seq = best_lstm_model(X_test_tensor).numpy().flatten()

            # Pad the missing initial predictions
            lstm_preds = np.full(len(y_test), np.nan)
            lstm_preds[best_seq_length - 1:] = lstm_preds_seq
            predictions['LSTM_Pred'] = lstm_preds

            valid_lstm_idx = ~np.isnan(lstm_preds)
            metrics['LSTM_RMSE'] = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
        else:
             predictions['LSTM_Pred'] = np.nan
             metrics['LSTM_RMSE'] = np.nan
    else:
        predictions['LSTM_Pred'] = np.nan
        metrics['LSTM_RMSE'] = np.nan

    # 8. Output to Excel
    print(f"Saving results to {output_file}...")
    metrics_df = pd.DataFrame(list(metrics.items()), columns=['Model', 'Test_RMSE'])

    with pd.ExcelWriter(output_file) as writer:
        predictions.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print("Done!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Soft Sensor Pipeline")
    parser.add_argument("lab_file", help="Path to laboratory data file (.xlsx)")
    parser.add_argument("rt_file", help="Path to real-time data file (.xlsx)")
    parser.add_argument("-o", "--output", default="output.xlsx", help="Output file path")

    args = parser.parse_args()
    main(args.lab_file, args.rt_file, args.output)
