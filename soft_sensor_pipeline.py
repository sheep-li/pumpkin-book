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
from torch.utils.data import TensorDataset, DataLoader

def parse_time_col(df):
    time_headers = ['time', 'date', 'timestamp', '时间', '日期']
    # Check headers
    for col in df.columns:
        if str(col).lower() in time_headers:
            df[col] = pd.to_datetime(df[col], errors='coerce')
            return col

    # Check by parsing
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            df[col] = pd.to_datetime(df[col], errors='coerce')
            return col
        except Exception:
            pass
    return None

def align_data(lab_df, rt_df):
    lab_time = parse_time_col(lab_df)
    rt_time = parse_time_col(rt_df)

    if not lab_time or not rt_time:
        raise ValueError("Could not detect time column in one or both datasets")

    lab_df = lab_df.dropna(subset=[lab_time]).sort_values(by=lab_time)
    rt_df = rt_df.dropna(subset=[rt_time]).sort_values(by=rt_time)

    aligned = pd.merge_asof(
        lab_df, rt_df,
        left_on=lab_time,
        right_on=rt_time,
        direction='backward',
        suffixes=('', '_rt')
    )

    rt_cols = [c for c in aligned.columns if c in rt_df.columns and c != rt_time]
    rt_cols_to_check = []
    for c in rt_cols:
        if c in lab_df.columns:
            rt_cols_to_check.append(c + '_rt')
        else:
            rt_cols_to_check.append(c)

    if len(rt_cols_to_check) > 0:
        aligned = aligned.dropna(subset=rt_cols_to_check, how='all')

    return aligned, lab_time

def select_features(X_train, y_train, threshold=0.1):
    X_train_num = X_train.select_dtypes(include=[np.number])
    correlations = X_train_num.apply(lambda x: x.corr(y_train))
    selected_cols = correlations[abs(correlations) > threshold].index.tolist()
    return selected_cols

def split_data(aligned_df, target_col):
    n = len(aligned_df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train = aligned_df.iloc[:train_end]
    val = aligned_df.iloc[train_end:val_end]
    test = aligned_df.iloc[val_end:]

    X_train, y_train = train.drop(columns=[target_col]), train[target_col]
    X_val, y_val = val.drop(columns=[target_col]), val[target_col]
    X_test, y_test = test.drop(columns=[target_col]), test[target_col]

    return X_train, y_train, X_val, y_val, X_test, y_test

def get_predefined_split(X_train, X_val):
    split_index = [-1] * len(X_train) + [0] * len(X_val)
    X_comb = pd.concat([X_train, X_val], axis=0)
    y_comb = pd.concat([y_train, y_val], axis=0) # y_comb will be handled outside
    pds = PredefinedSplit(test_fold=split_index)
    return X_comb, pds

def train_svr(X_train, y_train, X_val, y_val, X_test):
    X_comb = pd.concat([X_train, X_val], axis=0)
    y_comb = pd.concat([y_train, y_val], axis=0)
    split_index = [-1] * len(X_train) + [0] * len(X_val)

    # Fallback to standard CV if val set is empty
    cv = PredefinedSplit(test_fold=split_index) if len(X_val) > 0 else 3

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])

    param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto'],
        'svr__kernel': ['rbf', 'linear']
    }

    grid = GridSearchCV(pipeline, param_grid, cv=cv, scoring='neg_mean_squared_error')
    grid.fit(X_comb, y_comb)

    return grid.best_estimator_.predict(X_test)

def train_pls(X_train, y_train, X_val, y_val, X_test):
    X_comb = pd.concat([X_train, X_val], axis=0)
    y_comb = pd.concat([y_train, y_val], axis=0)
    split_index = [-1] * len(X_train) + [0] * len(X_val)
    cv = PredefinedSplit(test_fold=split_index) if len(X_val) > 0 else 3

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])

    max_components = min(X_train.shape[1], X_train.shape[0])
    # PLS requires n_components to be at least 1 and at most the number of features or samples
    components_to_test = [1, 2, 3, 5, 10]
    components_to_test = [c for c in components_to_test if c <= max_components]
    if not components_to_test:
        components_to_test = [1]

    param_grid = {
        'pls__n_components': components_to_test
    }

    grid = GridSearchCV(pipeline, param_grid, cv=cv, scoring='neg_mean_squared_error')
    grid.fit(X_comb, y_comb)

    preds = grid.best_estimator_.predict(X_test)
    return preds.flatten() # Prevent 2D array ValueError

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out

def create_sequences(X, y, seq_length):
    xs, ys = [], []
    for i in range(len(X) - seq_length + 1):
        xs.append(X.iloc[i:(i + seq_length)].values)
        ys.append(y.iloc[i + seq_length - 1])
    return np.array(xs), np.array(ys)

def train_lstm(X_train, y_train, X_val, y_val, X_test, y_test, seq_length=3):
    scaler_x = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler_x.fit_transform(X_train), columns=X_train.columns)
    X_val_scaled = pd.DataFrame(scaler_x.transform(X_val), columns=X_val.columns)
    X_test_scaled = pd.DataFrame(scaler_x.transform(X_test), columns=X_test.columns)

    # Needs to align with original target indices
    y_train_reset = y_train.reset_index(drop=True)
    y_val_reset = y_val.reset_index(drop=True)
    y_test_reset = y_test.reset_index(drop=True)

    X_seq_train, y_seq_train = create_sequences(X_train_scaled, y_train_reset, seq_length)
    X_seq_val, y_seq_val = create_sequences(X_val_scaled, y_val_reset, seq_length)
    X_seq_test, _ = create_sequences(X_test_scaled, y_test_reset, seq_length)

    if len(X_seq_train) == 0 or len(X_seq_val) == 0 or len(X_seq_test) == 0:
        # Fallback if dataset is too small
        return np.full(len(X_test), np.nan)

    train_data = TensorDataset(torch.tensor(X_seq_train, dtype=torch.float32), torch.tensor(y_seq_train, dtype=torch.float32))
    val_data = TensorDataset(torch.tensor(X_seq_val, dtype=torch.float32), torch.tensor(y_seq_val, dtype=torch.float32))

    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=32, shuffle=False)

    input_size = X_train.shape[1]

    # Simplified grid search for LSTM
    best_val_loss = float('inf')
    best_model_state = None
    best_hidden = 16

    for hidden_size in [16, 32]:
        model = LSTMModel(input_size, hidden_size)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

        epochs = 50
        patience = 10
        patience_counter = 0

        curr_best_val_loss = float('inf')
        curr_best_state = None

        for epoch in range(epochs):
            model.train()
            for batch_x, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_x)
                loss = criterion(outputs.view(-1), batch_y.view(-1))
                loss.backward()
                optimizer.step()

            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    outputs = model(batch_x)
                    loss = criterion(outputs.view(-1), batch_y.view(-1))
                    val_loss += loss.item()
            val_loss /= len(val_loader)

            if val_loss < curr_best_val_loss:
                curr_best_val_loss = val_loss
                curr_best_state = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    break

        if curr_best_val_loss < best_val_loss:
            best_val_loss = curr_best_val_loss
            best_model_state = curr_best_state
            best_hidden = hidden_size

    # Predict
    model = LSTMModel(input_size, best_hidden)
    model.load_state_dict(best_model_state)
    model.eval()
    with torch.no_grad():
        test_tensor = torch.tensor(X_seq_test, dtype=torch.float32)
        preds = model(test_tensor).view(-1).numpy()

    # Pad predictions to match original X_test length
    padded_preds = np.full(len(X_test), np.nan)
    padded_preds[seq_length - 1:] = preds
    return padded_preds

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Pipeline")
    parser.add_argument("lab_data", help="Laboratory data .xlsx file")
    parser.add_argument("rt_data", help="Real-time data .xlsx file")
    parser.add_argument("-o", "--output", default="test_output.xlsx", help="Output file")
    args = parser.parse_args()

    print(f"Reading data...")
    lab_df = pd.read_excel(args.lab_data)
    rt_df = pd.read_excel(args.rt_data)

    # Assume target is the first non-time column in lab data
    time_col = parse_time_col(lab_df)
    target_col = None
    for col in lab_df.columns:
        if col != time_col and pd.api.types.is_numeric_dtype(lab_df[col]):
            target_col = col
            break

    if not target_col:
        raise ValueError("Could not identify target numeric column in laboratory data.")

    print(f"Aligning data...")
    aligned_df, _ = align_data(lab_df, rt_df)

    # Drop rows where target is missing
    aligned_df = aligned_df.dropna(subset=[target_col])

    print(f"Splitting data...")
    X_train_full, y_train, X_val_full, y_val, X_test_full, y_test = split_data(aligned_df, target_col)

    print(f"Selecting features...")
    # Select features based on train data only
    selected_features = select_features(X_train_full, y_train)
    # Ensure selected features are in validation and test
    selected_features = [f for f in selected_features if f in X_val_full.columns]

    if len(selected_features) == 0:
        # Fallback if no features selected
        selected_features = [c for c in X_train_full.columns if pd.api.types.is_numeric_dtype(X_train_full[c])]

    X_train = X_train_full[selected_features].copy()
    X_val = X_val_full[selected_features].copy()
    X_test = X_test_full[selected_features].copy()

    # Impute missing values
    X_train = X_train.ffill().bfill()
    X_val = X_val.ffill().bfill()
    X_test = X_test.ffill().bfill()

    # Train and evaluate models
    print(f"Training SVR...")
    svr_preds = train_svr(X_train, y_train, X_val, y_val, X_test)

    print(f"Training PLS...")
    pls_preds = train_pls(X_train, y_train, X_val, y_val, X_test)

    print(f"Training LSTM...")
    lstm_preds = train_lstm(X_train, y_train, X_val, y_val, X_test, y_test)

    # Calculate RMSE
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    valid_lstm_idx = ~np.isnan(lstm_preds)
    if valid_lstm_idx.sum() > 0:
        lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        lstm_rmse = np.nan

    print(f"SVR RMSE: {svr_rmse}")
    print(f"PLS RMSE: {pls_rmse}")
    print(f"LSTM RMSE: {lstm_rmse}")

    # Prepare output
    results_df = X_test_full.copy()
    results_df[target_col] = y_test
    results_df['SVR_Pred'] = svr_preds
    results_df['PLS_Pred'] = pls_preds
    results_df['LSTM_Pred'] = lstm_preds

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output) as writer:
        results_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Results saved to {args.output}")

if __name__ == "__main__":
    main()
