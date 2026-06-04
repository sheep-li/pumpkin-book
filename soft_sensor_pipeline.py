import argparse
import pandas as pd
import numpy as np
import copy
from datetime import datetime
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# ---------------------------------------------------------
# PyTorch LSTM Model and Training Functions
# ---------------------------------------------------------
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x shape: (batch, seq_len, input_size)
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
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

def train_lstm(X_train, y_train, X_val, y_val, input_size, hidden_size, lr, seq_length, epochs=500, patience=20):
    # Ensure no NaNs
    if np.isnan(X_train).any() or np.isnan(y_train).any() or np.isnan(X_val).any() or np.isnan(y_val).any():
        return None, float('inf')

    # Standardize data
    scaler_x = StandardScaler()
    scaler_y = StandardScaler()

    X_train_scaled = scaler_x.fit_transform(X_train)
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1))
    X_val_scaled = scaler_x.transform(X_val)
    y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1))

    # Create sequences
    X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train_scaled, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val_scaled, seq_length)

    if len(X_train_seq) == 0 or len(X_val_seq) == 0:
        return None, float('inf')

    # Convert to tensors
    X_train_t = torch.tensor(X_train_seq, dtype=torch.float32)
    y_train_t = torch.tensor(y_train_seq, dtype=torch.float32)
    X_val_t = torch.tensor(X_val_seq, dtype=torch.float32)
    y_val_t = torch.tensor(y_val_seq, dtype=torch.float32)

    # Dataloaders
    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)

    # Model
    model = LSTMModel(input_size, hidden_size)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float('inf')
    best_model_state = None
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs.view(-1), batch_y.view(-1))
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_t)
            val_loss = criterion(val_outputs.view(-1), y_val_t.view(-1)).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    return {'model': model, 'scaler_x': scaler_x, 'scaler_y': scaler_y, 'seq_length': seq_length}, best_val_loss

def predict_lstm(lstm_dict, X, y):
    model = lstm_dict['model']
    scaler_x = lstm_dict['scaler_x']
    scaler_y = lstm_dict['scaler_y']
    seq_length = lstm_dict['seq_length']

    X_scaled = scaler_x.transform(X)
    X_seq, _ = create_sequences(X_scaled, y, seq_length)

    X_t = torch.tensor(X_seq, dtype=torch.float32)

    model.eval()
    with torch.no_grad():
        preds_scaled = model(X_t).numpy()

    preds = scaler_y.inverse_transform(preds_scaled).flatten()

    # Pad the beginning with NaNs because sliding window makes it shorter
    pad = np.full(seq_length - 1, np.nan)
    preds = np.concatenate([pad, preds])

    return preds


# ---------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Soft Sensor Pipeline")
    parser.add_argument("lab_data_file", help="Path to the laboratory data file (xlsx)")
    parser.add_argument("rt_data_file", help="Path to the real-time data file (xlsx)")
    parser.add_argument("-o", "--output", default="output.xlsx", help="Output file path (xlsx)")
    args = parser.parse_args()

    # 1. Load Data
    try:
        lab_df = pd.read_excel(args.lab_data_file)
        rt_df = pd.read_excel(args.rt_data_file)
    except Exception as e:
        print(f"Error loading Excel files: {e}")
        return

    # 2. Identify time columns
    time_headers = ['time', 'date', 'timestamp', '时间', '日期']

    def find_time_col(df):
        for col in df.columns:
            if str(col).lower() in time_headers:
                return col
        # Try to parse
        for col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                try:
                    pd.to_datetime(df[col].head(10))
                    return col
                except:
                    pass
        raise ValueError("Could not find a time column.")

    try:
        lab_time_col = find_time_col(lab_df)
        rt_time_col = find_time_col(rt_df)
    except ValueError as e:
        print(e)
        return

    # Convert to datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Target variable is the other column in lab data
    target_cols = [c for c in lab_df.columns if c != lab_time_col]
    if not target_cols:
        print("No target variable found in lab data.")
        return
    target_col = target_cols[0]

    # 3. Data Alignment
    # Drop NaT in time columns and sort
    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(by=lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(by=rt_time_col)

    # Merge asof
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Drop rows where real-time matching failed (all real-time columns are NaN)
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]
    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    # Forward/backward fill for remaining missing values
    merged_df = merged_df.ffill().bfill()
    merged_df = merged_df.reset_index(drop=True)

    # 4. Feature Selection & Train/Val/Test Split
    n_samples = len(merged_df)
    train_end = int(n_samples * 0.7)
    val_end = int(n_samples * 0.85)

    train_df = merged_df.iloc[:train_end]
    val_df = merged_df.iloc[train_end:val_end]
    test_df = merged_df.iloc[val_end:]

    # Select numeric features from train_df
    numeric_train = train_df.select_dtypes(include=[np.number])
    features = [c for c in numeric_train.columns if c != target_col and c != lab_time_col and c != rt_time_col]

    # Pearson correlation on training set
    selected_features = []
    for f in features:
        corr = numeric_train[f].corr(numeric_train[target_col])
        if pd.notna(corr) and abs(corr) > 0.1:
            selected_features.append(f)

    if not selected_features:
        print("No features selected (all correlations <= 0.1). Using all available numeric features.")
        selected_features = features

    print(f"Selected features: {selected_features}")

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    # Predefined split for GridSearchCV
    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))
    test_fold = np.concatenate([-1 * np.ones(len(y_train)), np.zeros(len(y_val))])
    ps = PredefinedSplit(test_fold)

    # Fallback CV if validation is too small
    cv_strategy = ps if len(y_val) > 0 else 3

    # 5. Model Training and Hyperparameter Tuning

    # --- SVR ---
    print("Tuning SVR...")
    svr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto', 0.1, 1],
        'svr__kernel': ['rbf', 'linear']
    }
    svr_grid = GridSearchCV(svr_pipeline, svr_param_grid, cv=cv_strategy, scoring='neg_mean_squared_error')
    svr_grid.fit(X_train_val, y_train_val)
    best_svr = svr_grid.best_estimator_

    # --- PLS ---
    print("Tuning PLS...")
    max_components = min(X_train_val.shape[1], X_train_val.shape[0])
    pls_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    pls_param_grid = {
        'pls__n_components': range(1, min(10, max_components + 1))
    }
    pls_grid = GridSearchCV(pls_pipeline, pls_param_grid, cv=cv_strategy, scoring='neg_mean_squared_error')
    pls_grid.fit(X_train_val, y_train_val)
    best_pls = pls_grid.best_estimator_

    # --- LSTM ---
    print("Tuning LSTM...")
    hidden_sizes = [16, 32]
    learning_rates = [0.01, 0.001]
    seq_lengths = [2, 3] # Keep short for small datasets

    best_lstm = None
    best_lstm_loss = float('inf')

    for hs in hidden_sizes:
        for lr in learning_rates:
            for seq_len in seq_lengths:
                # LSTM needs to be trained explicitly on train and evaluated on val
                lstm_dict, val_loss = train_lstm(
                    X_train, y_train, X_val, y_val,
                    input_size=len(selected_features),
                    hidden_size=hs, lr=lr, seq_length=seq_len
                )
                if lstm_dict is not None and val_loss < best_lstm_loss:
                    best_lstm_loss = val_loss
                    best_lstm = lstm_dict

    # 6. Evaluation on Test Set
    print("Evaluating on test set...")
    svr_preds = best_svr.predict(X_test)
    pls_preds = best_pls.predict(X_test).flatten() # Flatten PLS predictions

    if best_lstm is not None:
        lstm_preds = predict_lstm(best_lstm, X_test, y_test)
    else:
        lstm_preds = np.full(len(y_test), np.nan)

    # Calculate RMSE
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    # For LSTM, ignore padded NaNs
    valid_lstm_idx = ~np.isnan(lstm_preds)
    if valid_lstm_idx.any():
        lstm_rmse = mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]) ** 0.5
    else:
        lstm_rmse = np.nan

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    print("\nMetrics:")
    print(metrics_df)

    # Save to Excel
    test_time = test_df[lab_time_col].values

    predictions_df = pd.DataFrame({
        'Timestamp': test_time,
        'True_Target': y_test,
        'SVR_Pred': svr_preds,
        'PLS_Pred': pls_preds,
        'LSTM_Pred': lstm_preds
    })

    with pd.ExcelWriter(args.output, engine='openpyxl') as writer:
        predictions_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"\nPipeline completed. Results saved to {args.output}")

if __name__ == "__main__":
    main()
