import argparse
import pandas as pd
import numpy as np
import copy
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

def find_time_column(df):
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        # Check if the column name contains common time keywords
        if any(name in str(col).lower() for name in common_names):
            return col

    # Check for datetime types directly
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Try parsing first 10 rows
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]): continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except Exception:
            pass
    raise ValueError("Could not automatically detect a time column.")

def align_data(lab_file, rt_file):
    print("Loading datasets...")
    lab_df = pd.read_excel(lab_file)
    rt_df = pd.read_excel(rt_file)

    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Drop NaT
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort
    lab_df = lab_df.sort_values(lab_time_col)
    rt_df = rt_df.sort_values(rt_time_col)

    print(f"Aligning datasets using time columns '{lab_time_col}' and '{rt_time_col}'...")
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Drop rows where real-time matching failed
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]
    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    merged_df = merged_df.ffill().bfill()

    return merged_df, lab_time_col

def split_data(df, target_col):
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    return train_df, val_df, test_df

def select_features(train_df, target_col, time_col):
    numeric_df = train_df.select_dtypes(include=[np.number])
    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column '{target_col}' must be numeric.")

    correlations = numeric_df.corr()[target_col].abs()
    # Drop target itself and time column if present in numeric
    correlations = correlations.drop(target_col, errors='ignore')
    if time_col in correlations.index:
        correlations = correlations.drop(time_col, errors='ignore')

    selected_features = correlations[correlations > 0.1].index.tolist()
    print(f"Selected {len(selected_features)} features based on Pearson correlation > 0.1")
    return selected_features

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def create_sequences(data, targets, seq_length):
    xs = []
    ys = []
    for i in range(len(data) - seq_length + 1):
        x = data[i:(i + seq_length)]
        y = targets[i + seq_length - 1]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

def train_lstm(X_train, y_train, X_val, y_val, seq_length=3):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    if len(X_val) > 0:
        X_val_scaled = scaler.transform(X_val)
    else:
        # Fallback if no val set
        X_val_scaled = X_train_scaled[-10:]
        y_val = y_train[-10:]

    X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val, seq_length)

    if len(X_train_seq) == 0:
        raise ValueError("Training set too small for the given sequence length.")

    train_dataset = TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32), torch.tensor(y_train_seq, dtype=torch.float32))
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)

    val_dataset = TensorDataset(torch.tensor(X_val_seq, dtype=torch.float32), torch.tensor(y_val_seq, dtype=torch.float32))
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    input_size = X_train_seq.shape[2]
    hidden_size = 64
    model = LSTMModel(input_size, hidden_size)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    epochs = 100
    patience = 10
    best_loss = float('inf')
    best_model_state = None
    epochs_no_improve = 0

    for epoch in range(epochs):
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
                val_loss += loss.item() * batch_x.size(0)

        if len(val_loader.dataset) > 0:
            val_loss /= len(val_loader.dataset)

        if val_loss < best_loss:
            best_loss = val_loss
            best_model_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    if best_model_state:
        model.load_state_dict(best_model_state)
    return model, scaler, seq_length

def main():
    parser = argparse.ArgumentParser(description='Soft Sensing Data Pipeline')
    parser.add_argument('lab_data', help='Path to laboratory data file (.xlsx)')
    parser.add_argument('rt_data', help='Path to real-time data file (.xlsx)')
    parser.add_argument('-o', '--output', default='output.xlsx', help='Output Excel file path')
    args = parser.parse_args()

    merged_df, time_col = align_data(args.lab_data, args.rt_data)
    print(f"Data aligned. Shape: {merged_df.shape}")

    # Assuming target variable is the first numeric column from lab_data (excluding time)
    # The lab data columns are un-suffixed in merged_df
    lab_df_orig = pd.read_excel(args.lab_data)
    target_col = None
    for col in lab_df_orig.columns:
        if col != time_col and pd.api.types.is_numeric_dtype(lab_df_orig[col]):
            target_col = col
            break

    if target_col is None:
        raise ValueError("Could not automatically determine target variable from lab data.")
    print(f"Detected target variable: '{target_col}'")

    train_df, val_df, test_df = split_data(merged_df, target_col)
    selected_features = select_features(train_df, target_col, time_col)

    if not selected_features:
        raise ValueError("No features selected. Try a lower correlation threshold.")

    # Prepare data for scikit-learn
    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    # Combine train and val for GridSearchCV, using PredefinedSplit
    X_cv = np.vstack((X_train, X_val))
    y_cv = np.concatenate((y_train, y_val))
    test_fold = np.concatenate([-1 * np.ones(len(X_train)), np.zeros(len(X_val))])
    ps = PredefinedSplit(test_fold)

    print("\n--- Training SVR ---")
    svr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_params = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto'],
        'svr__epsilon': [0.01, 0.1]
    }
    svr_grid = GridSearchCV(svr_pipeline, svr_params, cv=ps, scoring='neg_mean_squared_error', n_jobs=-1)

    # Fallback to standard CV if val set is empty
    if len(X_val) == 0:
        svr_grid = GridSearchCV(svr_pipeline, svr_params, cv=3, scoring='neg_mean_squared_error', n_jobs=-1)
        svr_grid.fit(X_train, y_train)
    else:
        svr_grid.fit(X_cv, y_cv)
    print(f"Best SVR Params: {svr_grid.best_params_}")
    best_svr = svr_grid.best_estimator_

    print("\n--- Training PLS ---")
    pls_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])

    n_features = len(selected_features)
    max_components = min(n_features, len(X_train))
    n_comps = list(range(1, max_components + 1))
    # Limit components to avoid huge searches
    if len(n_comps) > 10:
        n_comps = n_comps[:10]

    pls_params = {
        'pls__n_components': n_comps
    }
    pls_grid = GridSearchCV(pls_pipeline, pls_params, cv=ps, scoring='neg_mean_squared_error', n_jobs=-1)

    if len(X_val) == 0:
        pls_grid = GridSearchCV(pls_pipeline, pls_params, cv=3, scoring='neg_mean_squared_error', n_jobs=-1)
        pls_grid.fit(X_train, y_train)
    else:
        pls_grid.fit(X_cv, y_cv)
    print(f"Best PLS Params: {pls_grid.best_params_}")
    best_pls = pls_grid.best_estimator_

    print("\n--- Training LSTM ---")
    seq_length = 3
    lstm_model, lstm_scaler, lstm_seq_length = train_lstm(X_train, y_train, X_val, y_val, seq_length=seq_length)
    print("LSTM Training complete.")

    print("\n--- Evaluating Models on Test Set ---")
    # SVR Predictions
    svr_preds = best_svr.predict(X_test)

    # PLS Predictions (flatten needed)
    pls_preds = best_pls.predict(X_test).flatten()

    # LSTM Predictions
    X_test_scaled = lstm_scaler.transform(X_test)
    X_test_seq, _ = create_sequences(X_test_scaled, y_test, lstm_seq_length)
    lstm_preds = np.full(len(X_test), np.nan)

    if len(X_test_seq) > 0:
        lstm_model.eval()
        with torch.no_grad():
            lstm_out = lstm_model(torch.tensor(X_test_seq, dtype=torch.float32)).numpy().flatten()
            lstm_preds[(lstm_seq_length - 1):] = lstm_out

    # Calculate RMSE
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    valid_lstm_idx = ~np.isnan(lstm_preds)
    if np.sum(valid_lstm_idx) > 0:
        lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        lstm_rmse = np.nan

    print(f"Test RMSE - SVR: {svr_rmse:.4f}, PLS: {pls_rmse:.4f}, LSTM: {lstm_rmse:.4f}")

    # Compile Predictions
    preds_df = pd.DataFrame({
        'Timestamp': test_df[time_col],
        'True Target': y_test,
        'SVR_Pred': svr_preds,
        'PLS_Pred': pls_preds,
        'LSTM_Pred': lstm_preds
    })

    # Compile Metrics
    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    print(f"\nSaving results to {args.output}...")
    with pd.ExcelWriter(args.output) as writer:
        preds_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print("Done.")

if __name__ == '__main__':
    main()
