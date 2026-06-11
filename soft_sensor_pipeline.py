import argparse
import pandas as pd
import numpy as np
import copy
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV, PredefinedSplit
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

def find_time_col(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    time_keywords = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if any(keyword in str(col).lower() for keyword in time_keywords):
            return col

    # Try parsing first 10 rows
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            try:
                pd.to_datetime(df[col].head(10))
                return col
            except:
                pass
    raise ValueError("Cannot automatically detect time column")

def align_data(lab_file, rt_file):
    lab_df = pd.read_excel(lab_file)
    rt_df = pd.read_excel(rt_file)

    lab_time_col = find_time_col(lab_df)
    rt_time_col = find_time_col(rt_df)

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(by=lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(by=rt_time_col)

    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Target is the non-time column from lab_data
    target_col = [col for col in lab_df.columns if col != lab_time_col][0]

    # Fill NAs
    merged_df = merged_df.ffill().bfill()

    return merged_df, target_col, lab_time_col

def create_sequences(X, y, seq_length):
    xs = []
    ys = []
    for i in range(len(X) - seq_length + 1):
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length - 1])
    return np.array(xs), np.array(ys)

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def train_lstm(X_train, y_train, X_val, y_val, seq_length, hidden_size, lr, epochs=100, patience=10):
    X_train_seq, y_train_seq = create_sequences(X_train, y_train, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val, y_val, seq_length)

    train_data = TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32), torch.tensor(y_train_seq, dtype=torch.float32))
    train_loader = DataLoader(train_data, batch_size=32, shuffle=False)

    val_data = TensorDataset(torch.tensor(X_val_seq, dtype=torch.float32), torch.tensor(y_val_seq, dtype=torch.float32))
    val_loader = DataLoader(val_data, batch_size=32, shuffle=False)

    model = LSTMModel(input_size=X_train.shape[1], hidden_size=hidden_size)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float('inf')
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
        val_loss /= len(val_data)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    model.load_state_dict(best_model_state)
    return model

def main():
    parser = argparse.ArgumentParser(description='Soft Sensor Pipeline')
    parser.add_argument('lab_file', help='Laboratory data xlsx file')
    parser.add_argument('rt_file', help='Real-time data xlsx file')
    parser.add_argument('-o', '--output', default='output.xlsx', help='Output xlsx file')
    args = parser.parse_args()

    # 1. Align Data
    print("Aligning data...")
    merged_df, target_col, time_col = align_data(args.lab_file, args.rt_file)

    # Sequential Split 70/15/15
    n = len(merged_df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = merged_df.iloc[:train_end]
    val_df = merged_df.iloc[train_end:val_end]
    test_df = merged_df.iloc[val_end:]

    # 2. Feature Selection (on training set only)
    print("Selecting features...")
    numeric_cols = train_df.select_dtypes(include=[np.number]).columns
    feature_cols = [c for c in numeric_cols if c != target_col]

    correlations = train_df[numeric_cols].corr()[target_col]
    selected_features = correlations[feature_cols][correlations[feature_cols].abs() > 0.1].index.tolist()

    if not selected_features:
        print("Warning: No features found with correlation > 0.1. Using all numeric features.")
        selected_features = feature_cols

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    # For sklearn models, combine train and val for GridSearchCV with PredefinedSplit
    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))
    test_fold = np.concatenate([-1 * np.ones(len(X_train)), np.zeros(len(X_val))])
    ps = PredefinedSplit(test_fold)

    # 3. Model Training & Hyperparameter Tuning
    print("Training SVR...")
    svr_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_params = {'svr__C': [0.1, 1, 10], 'svr__gamma': ['scale', 'auto', 0.1, 1]}
    svr_grid = GridSearchCV(svr_pipe, svr_params, cv=ps, scoring='neg_mean_squared_error')
    try:
        svr_grid.fit(X_train_val, y_train_val)
    except ValueError:
        # Fallback if PredefinedSplit fails
        svr_grid = GridSearchCV(svr_pipe, svr_params, cv=3, scoring='neg_mean_squared_error')
        svr_grid.fit(X_train_val, y_train_val)
    svr_preds = svr_grid.predict(X_test)
    svr_rmse = mean_squared_error(y_test, svr_preds) ** 0.5

    print("Training PLS...")
    pls_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    max_components = min(X_train_val.shape[1], X_train_val.shape[0])
    pls_params = {'pls__n_components': range(1, max_components + 1)}
    pls_grid = GridSearchCV(pls_pipe, pls_params, cv=ps, scoring='neg_mean_squared_error')
    try:
        pls_grid.fit(X_train_val, y_train_val)
    except ValueError:
        pls_grid = GridSearchCV(pls_pipe, pls_params, cv=3, scoring='neg_mean_squared_error')
        pls_grid.fit(X_train_val, y_train_val)
    pls_preds = pls_grid.predict(X_test).flatten()
    pls_rmse = mean_squared_error(y_test, pls_preds) ** 0.5

    print("Training LSTM...")
    # Standardize for LSTM
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # Simple grid search for LSTM
    seq_lengths = [3, 5]
    hidden_sizes = [16, 32]
    lrs = [0.01, 0.001]

    best_lstm_model = None
    best_lstm_val_loss = float('inf')
    best_seq_length = 3

    for seq_len in seq_lengths:
        for hs in hidden_sizes:
            for lr in lrs:
                try:
                    model = train_lstm(X_train_scaled, y_train, X_val_scaled, y_val, seq_len, hs, lr, epochs=50)

                    # Evaluate on validation
                    X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val, seq_len)
                    model.eval()
                    with torch.no_grad():
                        val_preds = model(torch.tensor(X_val_seq, dtype=torch.float32))
                        val_loss = mean_squared_error(y_val_seq, val_preds.numpy().flatten())

                    if val_loss < best_lstm_val_loss:
                        best_lstm_val_loss = val_loss
                        best_lstm_model = model
                        best_seq_length = seq_len
                except Exception as e:
                    print(f"LSTM training failed for seq_len={seq_len}, hs={hs}, lr={lr}: {e}")

    # Evaluate LSTM on test
    X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test, best_seq_length)
    best_lstm_model.eval()
    with torch.no_grad():
        lstm_test_preds = best_lstm_model(torch.tensor(X_test_seq, dtype=torch.float32)).numpy().flatten()

    lstm_rmse = mean_squared_error(y_test_seq, lstm_test_preds) ** 0.5

    # Pad LSTM predictions to match test_df length
    padded_lstm_preds = np.full(len(test_df), np.nan)
    padded_lstm_preds[best_seq_length-1:] = lstm_test_preds

    # 4. Save Results
    print("Saving results...")
    predictions_df = pd.DataFrame({
        'Time': test_df[time_col].values,
        'True_Target': y_test,
        'SVR_Pred': svr_preds,
        'PLS_Pred': pls_preds,
        'LSTM_Pred': padded_lstm_preds
    })

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output) as writer:
        predictions_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Results saved to {args.output}")

if __name__ == '__main__':
    main()
