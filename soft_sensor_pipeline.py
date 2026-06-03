import argparse
import pandas as pd
import numpy as np
import copy
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import math

def detect_time_column(df):
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # Try parsing first 10 rows
    for col in df.columns:
        if df[col].dtype in [np.float64, np.int64]:
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except:
            pass
    return None

def align_data(lab_df, rt_df, lab_time_col, rt_time_col):
    # Ensure time columns are datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Drop rows with NaT
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort by time
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    rt_cols_to_check = [col for col in rt_df.columns if col != rt_time_col]

    # Merge asof
    merged_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='backward', suffixes=('', '_rt'))

    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]

    # dropna if all right side columns are NaN
    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')
    merged_df = merged_df.ffill().bfill()
    return merged_df, rt_cols_in_merged

def split_data(df):
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]
    return train_df, val_df, test_df, train_end, val_end

def select_features(train_df, features, target_col):
    numeric_train = train_df[features + [target_col]].select_dtypes(include=[np.number])
    if target_col not in numeric_train.columns:
        raise ValueError(f"Target column '{target_col}' must be numeric.")

    correlations = numeric_train.corr()[target_col].drop(target_col)
    selected_features = correlations[correlations.abs() > 0.1].index.tolist()
    return selected_features

def get_predefined_split(X_train, X_val):
    test_fold = np.concatenate([np.full(len(X_train), -1), np.full(len(X_val), 0)])
    X_combined = pd.concat([X_train, X_val], axis=0)
    return X_combined, PredefinedSplit(test_fold)

def train_evaluate_sklearn(model, param_grid, X_train, y_train, X_val, y_val, X_test):
    X_combined, ps = get_predefined_split(X_train, X_val)
    y_combined = pd.concat([y_train, y_val], axis=0)

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', model)
    ])

    # Include pipeline step name in param_grid
    pipeline_param_grid = {f'model__{k}': v for k, v in param_grid.items()}

    cv = ps if len(X_val) > 0 else 3
    grid = GridSearchCV(pipeline, pipeline_param_grid, cv=cv, scoring='neg_root_mean_squared_error', n_jobs=-1)
    grid.fit(X_combined, y_combined)

    best_model = grid.best_estimator_
    preds = best_model.predict(X_test)
    if hasattr(preds, 'flatten'):
        preds = preds.flatten()
    return preds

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
        xs.append(X.iloc[i:(i + seq_length)].values)
        ys.append(y.iloc[i + seq_length - 1])
    return np.array(xs), np.array(ys)

def train_evaluate_lstm(X_train, y_train, X_val, y_val, X_test, y_test):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    X_train_scaled = pd.DataFrame(X_train_scaled)
    X_val_scaled = pd.DataFrame(X_val_scaled)
    X_test_scaled = pd.DataFrame(X_test_scaled)

    # Hyperparameter search space
    hidden_sizes = [16, 32]
    lrs = [0.01, 0.001]
    seq_lengths = [3, 5]

    best_val_loss = float('inf')
    best_model = None
    best_seq_length = 3

    for seq_length in seq_lengths:
        if len(X_train) <= seq_length or len(X_val) <= seq_length:
            continue

        X_tr_seq, y_tr_seq = create_sequences(X_train_scaled, y_train, seq_length)
        X_v_seq, y_v_seq = create_sequences(X_val_scaled, y_val, seq_length)

        train_dataset = TensorDataset(torch.tensor(X_tr_seq, dtype=torch.float32), torch.tensor(y_tr_seq, dtype=torch.float32))
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=False)

        val_dataset = TensorDataset(torch.tensor(X_v_seq, dtype=torch.float32), torch.tensor(y_v_seq, dtype=torch.float32))
        val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

        for hidden_size in hidden_sizes:
            for lr in lrs:
                model = LSTMModel(input_size=X_train.shape[1], hidden_size=hidden_size)
                criterion = nn.MSELoss()
                optimizer = torch.optim.Adam(model.parameters(), lr=lr)

                patience = 10
                patience_counter = 0
                local_best_val_loss = float('inf')
                local_best_model_state = None

                for epoch in range(100):
                    model.train()
                    for batch_x, batch_y in train_loader:
                        optimizer.zero_grad()
                        outputs = model(batch_x)
                        loss = criterion(outputs.view(-1), batch_y.view(-1))
                        loss.backward()
                        optimizer.step()

                    model.eval()
                    val_loss = 0
                    with torch.no_grad():
                        for batch_x, batch_y in val_loader:
                            outputs = model(batch_x)
                            loss = criterion(outputs.view(-1), batch_y.view(-1))
                            val_loss += loss.item()

                    val_loss /= len(val_loader)

                    if val_loss < local_best_val_loss:
                        local_best_val_loss = val_loss
                        local_best_model_state = copy.deepcopy(model.state_dict())
                        patience_counter = 0
                    else:
                        patience_counter += 1

                    if patience_counter >= patience:
                        break

                if local_best_val_loss < best_val_loss:
                    best_val_loss = local_best_val_loss
                    best_model = LSTMModel(input_size=X_train.shape[1], hidden_size=hidden_size)
                    best_model.load_state_dict(local_best_model_state)
                    best_seq_length = seq_length

    # Predict on test
    X_te_seq, y_te_seq = create_sequences(X_test_scaled, y_test, best_seq_length)
    if len(X_te_seq) > 0:
        best_model.eval()
        with torch.no_grad():
            preds = best_model(torch.tensor(X_te_seq, dtype=torch.float32)).view(-1).numpy()

        padded_preds = np.full(len(X_test), np.nan)
        padded_preds[best_seq_length - 1:] = preds
        return padded_preds
    else:
        return np.full(len(X_test), np.nan)


def main():
    parser = argparse.ArgumentParser(description="Soft Sensor Pipeline")
    parser.add_argument("lab_data", help="Laboratory data Excel file")
    parser.add_argument("rt_data", help="Real-time data Excel file")
    parser.add_argument("-o", "--output", default="output.xlsx", help="Output Excel file")
    args = parser.parse_args()

    lab_df = pd.read_excel(args.lab_data)
    rt_df = pd.read_excel(args.rt_data)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    if not lab_time_col or not rt_time_col:
        raise ValueError("Could not detect time columns.")

    print(f"Detected time columns: Lab -> {lab_time_col}, RT -> {rt_time_col}")

    # The lab data provides the target variables. We will just pick the first numeric non-time column as target for simplicity
    target_candidates = [c for c in lab_df.columns if c != lab_time_col and pd.api.types.is_numeric_dtype(lab_df[c])]
    if not target_candidates:
        raise ValueError("No numeric target variable found in lab data.")
    target_col = target_candidates[0]
    print(f"Target column: {target_col}")

    merged_df, rt_features = align_data(lab_df, rt_df, lab_time_col, rt_time_col)

    print(f"Merged data shape: {merged_df.shape}")

    train_df, val_df, test_df, train_end, val_end = split_data(merged_df)

    print(f"Split sizes: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")

    selected_features = select_features(train_df, rt_features, target_col)

    if not selected_features:
         print("Warning: No features selected with correlation > 0.1, using all available features.")
         selected_features = rt_features

    print(f"Selected features: {selected_features}")

    X_train = train_df[selected_features]
    y_train = train_df[target_col]
    X_val = val_df[selected_features]
    y_val = val_df[target_col]
    X_test = test_df[selected_features]
    y_test = test_df[target_col]

    print("Training SVR...")
    svr_param_grid = {'C': [0.1, 1, 10], 'epsilon': [0.01, 0.1, 1]}
    svr_preds = train_evaluate_sklearn(SVR(), svr_param_grid, X_train, y_train, X_val, y_val, X_test)

    print("Training PLS...")
    max_comp = min(len(selected_features), len(X_train) + len(X_val))
    pls_param_grid = {'n_components': range(1, min(max_comp + 1, 6))}
    pls_preds = train_evaluate_sklearn(PLSRegression(), pls_param_grid, X_train, y_train, X_val, y_val, X_test)

    print("Training LSTM...")
    lstm_preds = train_evaluate_lstm(X_train, y_train, X_val, y_val, X_test, y_test)

    # Calculate RMSE
    rmse_svr = mean_squared_error(y_test, svr_preds) ** 0.5
    rmse_pls = mean_squared_error(y_test, pls_preds) ** 0.5

    valid_lstm_idx = ~np.isnan(lstm_preds)
    if valid_lstm_idx.sum() > 0:
        rmse_lstm = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        rmse_lstm = np.nan

    print(f"RMSE: SVR={rmse_svr:.4f}, PLS={rmse_pls:.4f}, LSTM={rmse_lstm:.4f}")

    # Prepare output
    output_df = pd.DataFrame({
        'Timestamp': test_df[lab_time_col].values,
        'True_Value': y_test.values,
        'SVR_Pred': svr_preds,
        'PLS_Pred': pls_preds,
        'LSTM_Pred': lstm_preds
    })

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [rmse_svr, rmse_pls, rmse_lstm]
    })

    with pd.ExcelWriter(args.output) as writer:
        output_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Results saved to {args.output}")

if __name__ == "__main__":
    main()
