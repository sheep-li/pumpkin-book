import argparse
import pandas as pd
import numpy as np
from soft_sensing.data_processor import align_data
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import copy

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def create_sliding_windows(X, y, seq_length):
    xs = []
    ys = []
    for i in range(len(X) - seq_length):
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length])
    return np.array(xs), np.array(ys)

def train_lstm(X_train_scaled, y_train, X_val_scaled, y_val):
    best_model_state = None
    best_rmse = float('inf')
    best_seq_length = None

    # Setup scaler for input (we apply it externally and pass scaled data here for simplicity during window creation)

    for seq_length in [3, 5]:
        if len(X_train_scaled) <= seq_length or len(X_val_scaled) <= seq_length:
            continue

        X_tr_win, y_tr_win = create_sliding_windows(X_train_scaled, y_train, seq_length)
        X_va_win, y_va_win = create_sliding_windows(X_val_scaled, y_val, seq_length)

        train_dataset = TensorDataset(torch.tensor(X_tr_win, dtype=torch.float32), torch.tensor(y_tr_win, dtype=torch.float32))
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)

        X_va_t = torch.tensor(X_va_win, dtype=torch.float32)
        y_va_t = torch.tensor(y_va_win, dtype=torch.float32)

        for hidden_size in [16, 32]:
            for lr in [0.01, 0.001]:
                model = LSTMModel(X_train_scaled.shape[1], hidden_size)
                criterion = nn.MSELoss()
                optimizer = torch.optim.Adam(model.parameters(), lr=lr)

                epochs = 20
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
                    val_preds = model(X_va_t)
                    val_loss = criterion(val_preds.view(-1), y_va_t.view(-1))
                    rmse = torch.sqrt(val_loss).item()

                    if rmse < best_rmse:
                        best_rmse = rmse
                        best_model_state = copy.deepcopy(model.state_dict())
                        best_seq_length = seq_length
                        best_hidden_size = hidden_size

    return best_model_state, best_seq_length, best_hidden_size

def train_svr(X_train, y_train, X_val, y_val):
    best_model = None
    best_rmse = float('inf')

    # Simple grid search
    for C in [0.1, 1, 10]:
        for epsilon in [0.01, 0.1, 0.2]:
            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('svr', SVR(C=C, epsilon=epsilon))
            ])
            pipeline.fit(X_train, y_train)
            val_preds = pipeline.predict(X_val)
            rmse = np.sqrt(mean_squared_error(y_val, val_preds))

            if rmse < best_rmse:
                best_rmse = rmse
                best_model = pipeline

    return best_model

def train_pls(X_train, y_train, X_val, y_val):
    best_model = None
    best_rmse = float('inf')

    max_comp = min(X_train.shape[1], 10)
    if max_comp < 1:
        max_comp = 1

    for n_components in range(1, max_comp + 1):
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('pls', PLSRegression(n_components=n_components))
        ])
        pipeline.fit(X_train, y_train)
        val_preds = pipeline.predict(X_val).flatten()
        rmse = np.sqrt(mean_squared_error(y_val, val_preds))

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = pipeline

    return best_model

def select_features(train_df, target_col, threshold=0.1):
    # Filter strictly numeric columns
    numeric_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()

    if target_col not in numeric_cols:
        raise ValueError(f"Target column '{target_col}' must be numeric.")

    correlations = train_df[numeric_cols].corr()[target_col].abs()
    # Select features with correlation > threshold, excluding the target itself
    selected_features = correlations[(correlations > threshold) & (correlations.index != target_col)].index.tolist()

    return selected_features

def split_data(df, train_ratio=0.7, val_ratio=0.15):
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    return train_df, val_df, test_df

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Data Alignment and Modeling")
    parser.add_argument("lab_data", help="Laboratory data Excel file")
    parser.add_argument("rt_data", help="Real-time data Excel file")
    parser.add_argument("-o", "--output", required=True, help="Output Excel file path")
    parser.add_argument("-t", "--target", required=True, help="Target column name")

    args = parser.parse_args()

    print(f"Loading lab data from {args.lab_data}...")
    lab_df = pd.read_excel(args.lab_data)
    print(f"Loading real-time data from {args.rt_data}...")
    rt_df = pd.read_excel(args.rt_data)

    print("Aligning data...")
    merged_df, time_col = align_data(lab_df, rt_df)
    print(f"Aligned data shape: {merged_df.shape}")

    print("Splitting data...")
    train_df, val_df, test_df = split_data(merged_df)
    print(f"Train size: {len(train_df)}, Val size: {len(val_df)}, Test size: {len(test_df)}")

    print("Selecting features...")
    selected_features = select_features(train_df, args.target)
    print(f"Selected {len(selected_features)} features: {selected_features}")

    X_train = train_df[selected_features].values
    y_train = train_df[args.target].values
    X_val = val_df[selected_features].values
    y_val = val_df[args.target].values
    X_test = test_df[selected_features].values
    y_test = test_df[args.target].values

    print("Training SVR...")
    svr_model = train_svr(X_train, y_train, X_val, y_val)

    print("Training PLS...")
    pls_model = train_pls(X_train, y_train, X_val, y_val)

    print("Training LSTM...")
    # Standardize data for LSTM outside the windowing function
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    lstm_state, lstm_seq_len, lstm_hidden = train_lstm(X_train_scaled, y_train, X_val_scaled, y_val)

    print("Evaluating models on test set...")
    results = pd.DataFrame({'True_Value': y_test})

    # SVR
    svr_preds = svr_model.predict(X_test)
    results['SVR_Pred'] = svr_preds
    svr_rmse = np.sqrt(mean_squared_error(y_test, svr_preds))
    print(f"SVR Test RMSE: {svr_rmse:.4f}")

    # PLS
    pls_preds = pls_model.predict(X_test).flatten()
    results['PLS_Pred'] = pls_preds
    pls_rmse = np.sqrt(mean_squared_error(y_test, pls_preds))
    print(f"PLS Test RMSE: {pls_rmse:.4f}")

    # LSTM
    X_test_scaled = scaler.transform(X_test)

    # Needs sequence length for test set, pad beginning with zeros or slice test target
    # For simplicity, we create sliding windows and just drop the first seq_length targets
    if len(X_test_scaled) > lstm_seq_len:
        X_te_win, y_te_win = create_sliding_windows(X_test_scaled, y_test, lstm_seq_len)
        X_te_t = torch.tensor(X_te_win, dtype=torch.float32)

        lstm_model = LSTMModel(X_train_scaled.shape[1], lstm_hidden)
        lstm_model.load_state_dict(lstm_state)
        lstm_model.eval()

        with torch.no_grad():
            lstm_preds = lstm_model(X_te_t).view(-1).numpy()

        lstm_rmse = np.sqrt(mean_squared_error(y_te_win, lstm_preds))
        print(f"LSTM Test RMSE: {lstm_rmse:.4f}")

        # We need to pad the predictions to match the original y_test length for the output dataframe
        pad_preds = np.pad(lstm_preds, (lstm_seq_len, 0), constant_values=np.nan)
        results['LSTM_Pred'] = pad_preds
    else:
        print("Not enough test data for LSTM evaluation")
        results['LSTM_Pred'] = np.nan
        lstm_rmse = np.nan

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    print(f"Saving results to {args.output}...")
    with pd.ExcelWriter(args.output) as writer:
        results.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print("Done!")

if __name__ == "__main__":
    main()
