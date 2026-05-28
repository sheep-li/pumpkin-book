import argparse
import pandas as pd
import numpy as np
import copy
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline
import torch
import torch.nn as pd_nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

def find_time_column(df):
    possible_names = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in possible_names:
            return col
    for col in df.columns:
        try:
            if not np.issubdtype(df[col].dtype, np.number):
                pd.to_datetime(df[col].head(10))
                return col
        except:
            continue
    raise ValueError("Could not automatically find time column.")

def align_data(lab_df, rt_df):
    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(rt_time_col)

    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]

    merged_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='backward', suffixes=('', '_rt'))

    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]
    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    return merged_df, lab_time_col

def feature_selection(X_train, y_train):
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns
    X_train_num = X_train[numeric_cols]

    correlations = X_train_num.corrwith(y_train)
    selected_features = correlations[correlations.abs() > 0.1].index.tolist()
    print(f"Selected {len(selected_features)} features based on Pearson correlation.")
    return selected_features

class LSTMModel(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super(LSTMModel, self).__init__()
        self.lstm = torch.nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = torch.nn.Linear(hidden_size, 1)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        out = self.fc(lstm_out[:, -1, :])
        return out

def create_sequences(data, target, seq_length):
    xs = []
    ys = []
    for i in range(len(data) - seq_length + 1):
        x = data[i:(i + seq_length)]
        y = target[i + seq_length - 1]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

def train_lstm(X_train, y_train, X_val, y_val, input_size):
    seq_lengths = [3, 5]
    hidden_sizes = [16, 32]
    learning_rates = [0.01, 0.001]

    best_model = None
    best_val_loss = float('inf')
    best_params = {}

    for seq_len in seq_lengths:
        if len(X_train) <= seq_len or len(X_val) <= seq_len:
            continue

        X_tr_seq, y_tr_seq = create_sequences(X_train.values, y_train.values, seq_len)
        X_v_seq, y_v_seq = create_sequences(X_val.values, y_val.values, seq_len)

        train_loader = DataLoader(TensorDataset(torch.tensor(X_tr_seq, dtype=torch.float32), torch.tensor(y_tr_seq, dtype=torch.float32)), batch_size=32, shuffle=False)

        for hidden_size in hidden_sizes:
            for lr in learning_rates:
                model = LSTMModel(input_size, hidden_size)
                criterion = torch.nn.MSELoss()
                optimizer = optim.Adam(model.parameters(), lr=lr)

                epochs = 50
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
                    val_outputs = model(torch.tensor(X_v_seq, dtype=torch.float32))
                    val_loss = criterion(val_outputs.view(-1), torch.tensor(y_v_seq, dtype=torch.float32).view(-1)).item()

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_model = copy.deepcopy(model)
                    best_params = {'seq_len': seq_len, 'hidden_size': hidden_size, 'lr': lr}

    return best_model, best_params

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("lab_data_file", help="Path to lab data xlsx")
    parser.add_argument("rt_data_file", help="Path to rt data xlsx")
    parser.add_argument("-o", "--output", dest="output_file", required=True, help="Output xlsx file")
    args = parser.parse_args()

    # 1. Load and align data
    lab_df = pd.read_excel(args.lab_data_file)
    rt_df = pd.read_excel(args.rt_data_file)

    merged_df, time_col = align_data(lab_df, rt_df)

    # Identify target variable (assume it's the first non-time column from lab_data)
    lab_cols = [c for c in lab_df.columns if c != find_time_column(lab_df)]
    target_col = lab_cols[0]

    print(f"Target variable identified: {target_col}")

    # 2. Split data 70/15/15
    n = len(merged_df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = merged_df.iloc[:train_end]
    val_df = merged_df.iloc[train_end:val_end]
    test_df = merged_df.iloc[val_end:]

    # 3. Feature selection
    X_train_full = train_df.drop(columns=[time_col, target_col])
    y_train = train_df[target_col]

    selected_features = feature_selection(X_train_full, y_train)
    if not selected_features:
        print("No features selected. Using all numeric features.")
        selected_features = X_train_full.select_dtypes(include=[np.number]).columns.tolist()

    X_train = train_df[selected_features]
    X_val = val_df[selected_features]
    X_test = test_df[selected_features]

    y_val = val_df[target_col]
    y_test = test_df[target_col]

    # 4. SVR & PLS with Hyperparameter Optimization
    X_train_val = pd.concat([X_train, X_val])
    y_train_val = pd.concat([y_train, y_val])
    test_fold = np.concatenate([np.full(len(X_train), -1), np.zeros(len(X_val))])
    ps = PredefinedSplit(test_fold)
    cv_strategy = ps if len(X_val) > 0 else 3 # fallback

    # SVR
    svr_pipe = Pipeline([('scaler', StandardScaler()), ('svr', SVR())])
    svr_param_grid = {'svr__C': [0.1, 1, 10], 'svr__gamma': ['scale', 'auto']}
    svr_grid = GridSearchCV(svr_pipe, svr_param_grid, cv=cv_strategy, scoring='neg_mean_squared_error')
    svr_grid.fit(X_train_val, y_train_val)
    svr_preds = svr_grid.predict(X_test)
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5

    # PLS
    max_comp = min(len(selected_features), len(X_train_val))
    pls_pipe = Pipeline([('scaler', StandardScaler()), ('pls', PLSRegression())])
    pls_param_grid = {'pls__n_components': range(1, max_comp + 1) if max_comp > 0 else [1]}
    pls_grid = GridSearchCV(pls_pipe, pls_param_grid, cv=cv_strategy, scoring='neg_mean_squared_error')
    pls_grid.fit(X_train_val, y_train_val)
    pls_preds = pls_grid.predict(X_test).flatten()
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    # 5. LSTM Training
    # Standardize data for LSTM
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_val_scaled = pd.DataFrame(scaler.transform(X_val), columns=X_val.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

    lstm_model, lstm_params = train_lstm(X_train_scaled, y_train, X_val_scaled, y_val, len(selected_features))

    if lstm_model:
        seq_len = lstm_params['seq_len']
        if len(X_test_scaled) >= seq_len:
            X_te_seq, _ = create_sequences(X_test_scaled.values, y_test.values, seq_len)
            lstm_model.eval()
            with torch.no_grad():
                lstm_test_preds = lstm_model(torch.tensor(X_te_seq, dtype=torch.float32)).view(-1).numpy()

            # Pad predictions with NaNs to match test set length
            lstm_preds_full = np.full(len(y_test), np.nan)
            lstm_preds_full[seq_len - 1:] = lstm_test_preds

            valid_lstm_idx = ~np.isnan(lstm_preds_full)
            lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds_full[valid_lstm_idx]) ** 0.5
        else:
            lstm_preds_full = np.full(len(y_test), np.nan)
            lstm_rmse = np.nan
    else:
        lstm_preds_full = np.full(len(y_test), np.nan)
        lstm_rmse = np.nan

    # 6. Export Results
    results_df = pd.DataFrame({
        'Timestamp': test_df[time_col].values,
        'True_Value': y_test.values,
        'SVR_Pred': svr_preds,
        'PLS_Pred': pls_preds,
        'LSTM_Pred': lstm_preds_full
    })

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output_file) as writer:
        results_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Pipeline complete. Results saved to {args.output_file}")

if __name__ == "__main__":
    main()
