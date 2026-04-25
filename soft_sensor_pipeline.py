import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import copy
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error

def detect_time_col(df):
    """Detects the time column in a dataframe."""
    common_names = ['time', 'date', 'timestamp', 'datetime']

    # 1. Check for common names
    for col in df.columns:
        if any(name in str(col).lower() for name in common_names):
            try:
                # verify it can be converted to datetime
                pd.to_datetime(df[col].iloc[:10])
                return col
            except Exception:
                pass

    # 2. Heuristic check: try to parse first 10 rows (excluding purely numeric columns)
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].iloc[:10])
            return col
        except Exception:
            pass

    raise ValueError("Could not auto-detect time column in dataset.")

def load_and_align_data(lab_path, rt_path):
    print(f"Loading lab data from {lab_path}...")
    lab_df = pd.read_excel(lab_path)

    print(f"Loading RT data from {rt_path}...")
    rt_df = pd.read_excel(rt_path)

    lab_time_col = detect_time_col(lab_df)
    rt_time_col = detect_time_col(rt_df)

    print(f"Detected Lab Time Col: {lab_time_col}, RT Time Col: {rt_time_col}")

    # Convert to datetime and sort
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Merge asof
    print("Aligning data using merge_asof...")
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    # Drop rows where no RT data was matched (rt_time_col will be NaT)
    merged_df = merged_df.dropna(subset=[rt_time_col]).reset_index(drop=True)

    print(f"Aligned data shape: {merged_df.shape}")
    return merged_df, lab_time_col

def prepare_data_and_features(df, target_col, time_col):
    # Ensure target col is in dataframe
    if target_col not in df.columns:
        # Heuristic: assume target is the first numerical col from lab data
        pass # Handle in main for simplicity

    # Split data sequentially
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    print(f"Data split: Train({len(train_df)}), Val({len(val_df)}), Test({len(test_df)})")

    # Feature selection on training set
    # 1. Filter only numeric columns
    numeric_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()

    if target_col not in numeric_cols:
        raise ValueError(f"Target column {target_col} is not numeric.")

    features = [c for c in numeric_cols if c != target_col and 'id' not in c.lower()]

    # 2. Compute Pearson correlation with target
    selected_features = []
    for f in features:
        corr = train_df[f].corr(train_df[target_col])
        if not np.isnan(corr) and abs(corr) > 0.1:
            selected_features.append(f)

    print(f"Selected {len(selected_features)} features based on correlation > 0.1: {selected_features}")

    return train_df, val_df, test_df, selected_features

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Pipeline")
    parser.add_argument('lab_data', type=str, help="Path to lab data excel file (.xlsx)")
    parser.add_argument('rt_data', type=str, help="Path to real-time data excel file (.xlsx)")
    parser.add_argument('-o', '--output', type=str, required=True, help="Output excel file path (.xlsx)")

    args = parser.parse_args()

    merged_df, time_col = load_and_align_data(args.lab_data, args.rt_data)

    # Heuristic for target column: second column from lab data (first was time)
    # We will let user specify or guess. Let's guess it's 'TargetVar' or similar,
    # but more robustly, we can assume it's the only remaining numeric column from lab_df
    # For now, let's just find the first numeric column from lab_data that is not the time column or an ID
    lab_df = pd.read_excel(args.lab_data)
    lab_numeric = lab_df.select_dtypes(include=[np.number]).columns.tolist()
    possible_targets = [c for c in lab_numeric if 'id' not in c.lower() and c != time_col]
    if not possible_targets:
        raise ValueError("Could not auto-detect target column in lab data.")
    target_col = possible_targets[0]
    print(f"Auto-detected Target Col: {target_col}")

    train_df, val_df, test_df, selected_features = prepare_data_and_features(merged_df, target_col, time_col)

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    print("\n--- Training SVR ---")
    best_svr_model = None
    best_svr_rmse = float('inf')
    best_svr_params = {}

    for C in [0.1, 1.0, 10.0]:
        for epsilon in [0.01, 0.1, 0.2]:
            model = Pipeline([
                ('scaler', StandardScaler()),
                ('svr', SVR(C=C, epsilon=epsilon))
            ])
            model.fit(X_train, y_train)
            val_preds = model.predict(X_val)
            rmse = np.sqrt(mean_squared_error(y_val, val_preds))
            if rmse < best_svr_rmse:
                best_svr_rmse = rmse
                best_svr_model = model
                best_svr_params = {'C': C, 'epsilon': epsilon}

    print(f"Best SVR params: {best_svr_params}, Val RMSE: {best_svr_rmse:.4f}")

    print("\n--- Training PLS ---")
    best_pls_model = None
    best_pls_rmse = float('inf')
    best_pls_params = {}

    max_components = min(len(selected_features), 10)
    for n_components in range(1, max_components + 1):
        model = Pipeline([
            ('scaler', StandardScaler()),
            ('pls', PLSRegression(n_components=n_components))
        ])
        model.fit(X_train, y_train)
        val_preds = model.predict(X_val).flatten()
        rmse = np.sqrt(mean_squared_error(y_val, val_preds))
        if rmse < best_pls_rmse:
            best_pls_rmse = rmse
            best_pls_model = model
            best_pls_params = {'n_components': n_components}

    print(f"Best PLS params: {best_pls_params}, Val RMSE: {best_pls_rmse:.4f}")

    # Store models for test evaluation
    models = {
        'SVR': best_svr_model,
        'PLS': best_pls_model
    }

    print("\n--- Training PyTorch LSTM ---")
    # Standardize data for LSTM
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train_scaled = scaler_X.fit_transform(X_train)
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()

    X_val_scaled = scaler_X.transform(X_val)
    y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1)).flatten()

    X_test_scaled = scaler_X.transform(X_test)
    y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).flatten()

    def create_sequences(X, y, seq_length):
        xs, ys = [], []
        if len(X) <= seq_length:
            return np.array(xs), np.array(ys)
        for i in range(len(X) - seq_length):
            xs.append(X[i:(i + seq_length)])
            ys.append(y[i + seq_length])
        return np.array(xs), np.array(ys)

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

    best_lstm_model = None
    best_lstm_rmse = float('inf')
    best_lstm_params = {}
    best_lstm_seq_length = 3

    input_size = len(selected_features)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    for seq_length in [3, 5]:
        X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train_scaled, seq_length)
        X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val_scaled, seq_length)

        if len(X_train_seq) == 0 or len(X_val_seq) == 0:
            continue

        X_train_t = torch.tensor(X_train_seq, dtype=torch.float32).to(device)
        y_train_t = torch.tensor(y_train_seq, dtype=torch.float32).to(device)
        X_val_t = torch.tensor(X_val_seq, dtype=torch.float32).to(device)
        y_val_t = torch.tensor(y_val_seq, dtype=torch.float32).to(device)

        for hidden_size in [16, 32]:
            for lr in [0.01, 0.001]:
                model = LSTMModel(input_size, hidden_size).to(device)
                criterion = nn.MSELoss()
                optimizer = torch.optim.Adam(model.parameters(), lr=lr)

                epochs = 100
                best_val_loss_inner = float('inf')
                best_model_state = None
                patience = 10
                patience_counter = 0

                for epoch in range(epochs):
                    model.train()
                    optimizer.zero_grad()
                    outputs = model(X_train_t)
                    loss = criterion(outputs.view(-1), y_train_t.view(-1))
                    loss.backward()
                    optimizer.step()

                    model.eval()
                    with torch.no_grad():
                        val_outputs = model(X_val_t)
                        val_loss = criterion(val_outputs.view(-1), y_val_t.view(-1)).item()

                    if val_loss < best_val_loss_inner:
                        best_val_loss_inner = val_loss
                        best_model_state = copy.deepcopy(model.state_dict())
                        patience_counter = 0
                    else:
                        patience_counter += 1

                    if patience_counter >= patience:
                        break

                # Evaluate best inner model on val set in original scale
                model.load_state_dict(best_model_state)
                model.eval()
                with torch.no_grad():
                    val_preds_scaled = model(X_val_t).cpu().numpy().flatten()

                val_preds = scaler_y.inverse_transform(val_preds_scaled.reshape(-1, 1)).flatten()
                rmse = np.sqrt(mean_squared_error(y_val[seq_length:], val_preds))

                if rmse < best_lstm_rmse:
                    best_lstm_rmse = rmse
                    best_lstm_model = model
                    best_lstm_params = {'seq_length': seq_length, 'hidden_size': hidden_size, 'lr': lr}
                    best_lstm_seq_length = seq_length

    print(f"Best LSTM params: {best_lstm_params}, Val RMSE: {best_lstm_rmse:.4f}")

    # Bundle scaler and seq_length with model for test evaluation
    models['LSTM'] = {
        'model': best_lstm_model,
        'scaler_X': scaler_X,
        'scaler_y': scaler_y,
        'seq_length': best_lstm_seq_length,
        'device': device
    }

    print("\n--- Evaluating on Test Set ---")
    test_results = test_df[[time_col, target_col]].copy()
    test_results.rename(columns={target_col: 'True_Target'}, inplace=True)

    # SVR
    svr_model = models['SVR']
    svr_preds = svr_model.predict(X_test)
    test_results['SVR_Pred'] = svr_preds
    svr_rmse = np.sqrt(mean_squared_error(y_test, svr_preds))
    print(f"Test SVR RMSE: {svr_rmse:.4f}")

    # PLS
    pls_model = models['PLS']
    pls_preds = pls_model.predict(X_test).flatten()
    test_results['PLS_Pred'] = pls_preds
    pls_rmse = np.sqrt(mean_squared_error(y_test, pls_preds))
    print(f"Test PLS RMSE: {pls_rmse:.4f}")

    # LSTM
    lstm_dict = models['LSTM']
    lstm_model = lstm_dict['model']
    scaler_X = lstm_dict['scaler_X']
    scaler_y = lstm_dict['scaler_y']
    seq_length = lstm_dict['seq_length']
    device = lstm_dict['device']

    lstm_preds = np.full(len(test_df), np.nan)
    if len(X_test) > seq_length:
        X_test_scaled = scaler_X.transform(X_test)

        def create_test_sequences(X, seq_length):
            xs = []
            for i in range(len(X) - seq_length):
                xs.append(X[i:(i + seq_length)])
            return np.array(xs)

        X_test_seq = create_test_sequences(X_test_scaled, seq_length)
        if len(X_test_seq) > 0:
            X_test_t = torch.tensor(X_test_seq, dtype=torch.float32).to(device)
            lstm_model.eval()
            with torch.no_grad():
                preds_scaled = lstm_model(X_test_t).cpu().numpy().flatten()
            preds_orig = scaler_y.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()
            lstm_preds[seq_length:] = preds_orig

    test_results['LSTM_Pred'] = lstm_preds

    # Calculate LSTM RMSE ignoring initial padded NaNs
    valid_lstm_idx = ~np.isnan(lstm_preds)
    if valid_lstm_idx.sum() > 0:
        lstm_rmse = np.sqrt(mean_squared_error(y_test[valid_lstm_idx], lstm_preds[valid_lstm_idx]))
    else:
        lstm_rmse = float('inf')
    print(f"Test LSTM RMSE: {lstm_rmse:.4f}")

    # Output to Excel
    print(f"\nSaving results to {args.output}...")
    with pd.ExcelWriter(args.output, engine='openpyxl') as writer:
        test_results.to_excel(writer, sheet_name='Test_Predictions', index=False)

        metrics_df = pd.DataFrame({
            'Model': ['SVR', 'PLS', 'LSTM'],
            'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
        })
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print("Pipeline completed successfully.")

if __name__ == '__main__':
    main()
