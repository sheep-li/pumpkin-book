import argparse
import pandas as pd
import numpy as np
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
import torch.optim as optim
import copy

def load_and_preprocess_data(lab_file, rt_file):
    # Load data
    lab_df = pd.read_excel(lab_file)
    rt_df = pd.read_excel(rt_file)

    # Automatically detect time columns
    def get_time_col(df):
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                return col
        for col in df.columns:
            if any(term in str(col).lower() for term in ['time', 'date', 'timestamp', '时间', '日期']):
                try:
                    df[col] = pd.to_datetime(df[col])
                    return col
                except Exception:
                    pass
        for col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                try:
                    df[col] = pd.to_datetime(df[col])
                    return col
                except Exception:
                    pass
        raise ValueError("Could not detect time column")

    lab_time_col = get_time_col(lab_df)
    rt_time_col = get_time_col(rt_df)

    # Drop NaNs in time columns and sort
    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(by=lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(by=rt_time_col)

    # Data alignment using merge_asof
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]
    merged_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='backward', suffixes=('', '_rt'))

    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]
    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    merged_df = merged_df.ffill().bfill()

    target_col = [c for c in lab_df.columns if c != lab_time_col][0] # Assuming first non-time column in lab data is target

    return merged_df, lab_time_col, target_col

def feature_selection(train_df, target_col):
    numeric_df = train_df.select_dtypes(include=[np.number])
    if target_col not in numeric_df.columns:
        raise ValueError("Target column must be numeric")

    correlations = numeric_df.corr()[target_col].abs()
    selected_features = correlations[correlations > 0.1].index.tolist()
    if target_col in selected_features:
        selected_features.remove(target_col)
    return selected_features

def create_sequences(X, y, seq_length):
    xs = []
    ys = []
    for i in range(len(X) - seq_length + 1):
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length - 1])
    return np.array(xs), np.array(ys)

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        _, (hn, _) = self.lstm(x)
        out = self.fc(hn[-1])
        return out

def train_lstm(X_train, y_train, X_val, y_val, param_grid):
    best_loss = float('inf')
    best_model_state = None
    best_params = None

    for hidden_size in param_grid['hidden_size']:
        for lr in param_grid['lr']:
            for seq_length in param_grid['seq_length']:
                if len(X_train) < seq_length or len(X_val) < seq_length:
                    continue

                X_tr_seq, y_tr_seq = create_sequences(X_train, y_train, seq_length)
                X_val_seq, y_val_seq = create_sequences(X_val, y_val, seq_length)

                model = LSTMModel(X_train.shape[1], hidden_size)
                criterion = nn.MSELoss()
                optimizer = optim.Adam(model.parameters(), lr=lr)

                epochs = 100
                patience = 10
                patience_counter = 0
                val_min_loss = float('inf')

                for epoch in range(epochs):
                    model.train()
                    optimizer.zero_grad()
                    inputs = torch.tensor(X_tr_seq, dtype=torch.float32)
                    targets = torch.tensor(y_tr_seq, dtype=torch.float32)
                    outputs = model(inputs)
                    loss = criterion(outputs.view(-1), targets.view(-1))
                    loss.backward()
                    optimizer.step()

                    model.eval()
                    with torch.no_grad():
                        val_inputs = torch.tensor(X_val_seq, dtype=torch.float32)
                        val_targets = torch.tensor(y_val_seq, dtype=torch.float32)
                        val_outputs = model(val_inputs)
                        val_loss = criterion(val_outputs.view(-1), val_targets.view(-1)).item()

                    if val_loss < val_min_loss:
                        val_min_loss = val_loss
                        patience_counter = 0
                    else:
                        patience_counter += 1

                    if patience_counter >= patience:
                        break

                if val_min_loss < best_loss:
                    best_loss = val_min_loss
                    best_model_state = copy.deepcopy(model.state_dict())
                    best_params = {'hidden_size': hidden_size, 'lr': lr, 'seq_length': seq_length}

    return best_model_state, best_params

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("lab_file", help="Path to laboratory data Excel file")
    parser.add_argument("rt_file", help="Path to real-time data Excel file")
    parser.add_argument("-o", "--output", default="output.xlsx", help="Output Excel file path")
    args = parser.parse_args()

    # 1. Data Alignment
    df, time_col, target_col = load_and_preprocess_data(args.lab_file, args.rt_file)

    # 2. Split Data (70% Train, 15% Val, 15% Test)
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    # 3. Feature Selection
    features = feature_selection(train_df, target_col)
    if not features:
        raise ValueError("No correlated features found.")

    X_train, y_train = train_df[features].values, train_df[target_col].values
    X_val, y_val = val_df[features].values, val_df[target_col].values
    X_test, y_test = test_df[features].values, test_df[target_col].values

    # PredefinedSplit for GridSearch
    split_index = [-1] * len(X_train) + [0] * len(X_val)
    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))
    pds = PredefinedSplit(test_fold=split_index)
    cv_strategy = pds if len(X_val) > 0 else 3

    # 4. Modeling
    predictions_df = pd.DataFrame({
        'Timestamp': test_df[time_col].values,
        'True_Target': y_test
    })
    metrics = {}

    # SVR
    svr_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_params = {'svr__C': [0.1, 1, 10], 'svr__gamma': ['scale', 'auto', 0.1, 1]}
    svr_grid = GridSearchCV(svr_pipe, svr_params, cv=cv_strategy, scoring='neg_mean_squared_error')
    svr_grid.fit(X_train_val, y_train_val)
    svr_preds = svr_grid.predict(X_test)
    predictions_df['SVR_Pred'] = svr_preds
    metrics['SVR'] = mean_squared_error(y_test, svr_preds) ** 0.5

    # PLS
    max_components = min(len(features), len(X_train_val))
    pls_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    pls_params = {'pls__n_components': range(1, max_components + 1)}
    pls_grid = GridSearchCV(pls_pipe, pls_params, cv=cv_strategy, scoring='neg_mean_squared_error')
    pls_grid.fit(X_train_val, y_train_val)
    pls_preds = pls_grid.predict(X_test).flatten()
    predictions_df['PLS_Pred'] = pls_preds
    metrics['PLS'] = mean_squared_error(y_test, pls_preds) ** 0.5

    # LSTM
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    lstm_params = {
        'hidden_size': [16, 32],
        'lr': [0.01, 0.001],
        'seq_length': [3, 5]
    }
    best_lstm_state, best_lstm_p = train_lstm(X_train_scaled, y_train, X_val_scaled, y_val, lstm_params)

    if best_lstm_state and best_lstm_p:
        seq_len = best_lstm_p['seq_length']
        if len(X_test_scaled) >= seq_len:
            X_test_seq, _ = create_sequences(X_test_scaled, y_test, seq_len)

            lstm_model = LSTMModel(X_train_scaled.shape[1], best_lstm_p['hidden_size'])
            lstm_model.load_state_dict(best_lstm_state)
            lstm_model.eval()

            with torch.no_grad():
                inputs = torch.tensor(X_test_seq, dtype=torch.float32)
                lstm_preds_seq = lstm_model(inputs).view(-1).numpy()

            lstm_preds = np.full(len(y_test), np.nan)
            lstm_preds[seq_len - 1:] = lstm_preds_seq

            predictions_df['LSTM_Pred'] = lstm_preds

            valid_lstm_idx = ~np.isnan(lstm_preds)
            if np.any(valid_lstm_idx):
                metrics['LSTM'] = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
            else:
                metrics['LSTM'] = np.nan
        else:
            predictions_df['LSTM_Pred'] = np.nan
            metrics['LSTM'] = np.nan
    else:
        predictions_df['LSTM_Pred'] = np.nan
        metrics['LSTM'] = np.nan

    # 5. Output Results
    metrics_df = pd.DataFrame(list(metrics.items()), columns=['Model', 'Test_RMSE'])

    with pd.ExcelWriter(args.output) as writer:
        predictions_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Pipeline completed successfully. Results saved to {args.output}")

if __name__ == "__main__":
    main()
