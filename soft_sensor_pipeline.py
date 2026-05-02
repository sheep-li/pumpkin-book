import argparse
import pandas as pd
import numpy as np
import copy
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import PredefinedSplit, GridSearchCV
from sklearn.metrics import root_mean_squared_error
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

def detect_time_col(df):
    for col in df.columns:
        if str(col).lower() in ['time', 'date', 'timestamp']:
            return col

    # Try parsing first 10 rows
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except:
            pass
    raise ValueError("Could not detect time column")

def align_data(lab_df, rt_df):
    lab_time_col = detect_time_col(lab_df)
    rt_time_col = detect_time_col(rt_df)

    lab_df = lab_df.dropna(subset=[lab_time_col]).copy()
    rt_df = rt_df.dropna(subset=[rt_time_col]).copy()

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.sort_values(lab_time_col)
    rt_df = rt_df.sort_values(rt_time_col)

    merged_df = pd.merge_asof(
        lab_df, rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    rt_cols_to_check = [col + '_rt' if col in lab_df.columns and col != lab_time_col and col != rt_time_col else col
                        for col in rt_df.columns if col != rt_time_col]

    merged_df = merged_df.dropna(subset=rt_cols_to_check, how='all').reset_index(drop=True)
    return merged_df, lab_time_col

def create_sequences(data, targets, seq_length):
    xs = []
    ys = []
    for i in range(len(data) - seq_length + 1):
        # Include current timestep in sequence: x spans from i to i+seq_length-1
        x = data[i:(i + seq_length)]
        # Target corresponding to the last timestamp in the sequence
        y = targets[i + seq_length - 1]
        xs.append(x)
        ys.append(y)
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

def main():
    parser = argparse.ArgumentParser(description="Soft Sensor Pipeline")
    parser.add_argument("lab_data_file", help="Path to laboratory data Excel file")
    parser.add_argument("rt_data_file", help="Path to real-time data Excel file")
    parser.add_argument("-o", "--output_file", required=True, help="Path to output Excel file")
    args = parser.parse_args()

    # Load data
    lab_df = pd.read_excel(args.lab_data_file)
    rt_df = pd.read_excel(args.rt_data_file)

    # Align data
    aligned_df, time_col = align_data(lab_df, rt_df)

    # Split data sequentially
    n = len(aligned_df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = aligned_df.iloc[:train_end].copy()
    val_df = aligned_df.iloc[train_end:val_end].copy()
    test_df = aligned_df.iloc[val_end:].copy()

    # Target variable (assume it's the first numeric column from lab data that is not the time column)
    numeric_lab_cols = [col for col in lab_df.columns if pd.api.types.is_numeric_dtype(lab_df[col]) and col != time_col]
    if not numeric_lab_cols:
         raise ValueError("No numeric target column found in lab data")
    target_col = numeric_lab_cols[0]

    # Feature selection based on Pearson correlation (using only training set)
    numeric_train_df = train_df.select_dtypes(include=[np.number])
    correlations = numeric_train_df.corr()[target_col].abs()
    selected_features = correlations[correlations > 0.1].index.tolist()
    if target_col in selected_features:
        selected_features.remove(target_col)

    # Drop columns that have NaNs to simplify
    train_df = train_df.dropna(subset=selected_features + [target_col])
    val_df = val_df.dropna(subset=selected_features + [target_col])
    test_df = test_df.dropna(subset=selected_features + [target_col])

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))

    test_fold = np.concatenate([-1 * np.ones(len(X_train)), np.zeros(len(X_val))])
    ps = PredefinedSplit(test_fold)

    results = test_df[[time_col, target_col]].copy()
    metrics = {}

    # 1. SVR
    svr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    svr_param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto'],
        'svr__kernel': ['rbf', 'linear']
    }
    svr_search = GridSearchCV(svr_pipeline, svr_param_grid, cv=ps, scoring='neg_root_mean_squared_error')
    svr_search.fit(X_train_val, y_train_val)
    svr_preds = svr_search.predict(X_test)
    results['SVR_Prediction'] = svr_preds
    metrics['SVR_RMSE'] = root_mean_squared_error(y_test, svr_preds)

    # 2. PLS
    pls_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    max_components = min(X_train.shape[1], 10)
    pls_param_grid = {
        'pls__n_components': range(1, max_components + 1)
    }
    pls_search = GridSearchCV(pls_pipeline, pls_param_grid, cv=ps, scoring='neg_root_mean_squared_error')
    pls_search.fit(X_train_val, y_train_val)
    pls_preds = pls_search.predict(X_test).flatten()
    results['PLS_Prediction'] = pls_preds
    metrics['PLS_RMSE'] = root_mean_squared_error(y_test, pls_preds)

    # 3. LSTM
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    best_lstm_rmse = float('inf')
    best_lstm_preds = None

    # Simple grid search for LSTM
    seq_lengths = [3, 5]
    hidden_sizes = [16, 32]
    lrs = [0.01, 0.001]

    best_overall_val_loss = float('inf')
    best_overall_model_state = None
    best_seq_length = None

    for seq_length in seq_lengths:
        if len(X_train_scaled) <= seq_length or len(X_val_scaled) <= seq_length:
            continue

        X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train, seq_length)
        X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val, seq_length)

        train_data = TensorDataset(torch.from_numpy(X_train_seq).float(), torch.from_numpy(y_train_seq).float())
        train_loader = DataLoader(train_data, batch_size=32, shuffle=False)

        X_val_t = torch.from_numpy(X_val_seq).float()
        y_val_t = torch.from_numpy(y_val_seq).float()

        for hidden_size in hidden_sizes:
            for lr in lrs:
                model = LSTMModel(input_size=X_train.shape[1], hidden_size=hidden_size)
                criterion = nn.MSELoss()
                optimizer = torch.optim.Adam(model.parameters(), lr=lr)

                best_val_loss = float('inf')
                best_model_state = None
                patience = 10
                patience_counter = 0

                for epoch in range(100):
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

                if best_val_loss < best_overall_val_loss:
                    best_overall_val_loss = best_val_loss
                    best_overall_model_state = copy.deepcopy(best_model_state)
                    best_seq_length = seq_length
                    # We also need the model architecture parameters to reconstruct it
                    best_hidden_size = hidden_size

    if best_overall_model_state is not None:
        best_model = LSTMModel(input_size=X_train.shape[1], hidden_size=best_hidden_size)
        best_model.load_state_dict(best_overall_model_state)
        best_model.eval()
        with torch.no_grad():
            X_test_seq, _ = create_sequences(X_test_scaled, y_test, best_seq_length)
            if len(X_test_seq) > 0:
                test_outputs = best_model(torch.from_numpy(X_test_seq).float())
                test_preds = test_outputs.view(-1).numpy()

                # Pad the first seq_length - 1 elements with NaN
                padded_preds = np.concatenate([np.full(best_seq_length - 1, np.nan), test_preds])

                # Calculate RMSE on valid predictions
                valid_idx = ~np.isnan(padded_preds)
                if np.sum(valid_idx) > 0:
                    best_lstm_rmse = root_mean_squared_error(y_test[valid_idx], padded_preds[valid_idx])
                    best_lstm_preds = padded_preds

    if best_lstm_preds is not None:
        results['LSTM_Prediction'] = best_lstm_preds
        metrics['LSTM_RMSE'] = best_lstm_rmse
    else:
        results['LSTM_Prediction'] = np.nan
        metrics['LSTM_RMSE'] = np.nan

    # Save to Excel
    with pd.ExcelWriter(args.output_file) as writer:
        results.to_excel(writer, sheet_name='Predictions', index=False)
        pd.DataFrame([metrics]).to_excel(writer, sheet_name='Metrics', index=False)

if __name__ == "__main__":
    main()
