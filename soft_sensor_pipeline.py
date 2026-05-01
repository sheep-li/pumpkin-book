import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import copy
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import GridSearchCV

def detect_time_column(df):
    """Detect the time column in a dataframe."""
    common_names = ['time', 'date', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # Try parsing first 10 rows
    for col in df.select_dtypes(exclude=['number']).columns:
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except:
            pass
    raise ValueError("Could not automatically detect a time column.")

def align_data(lab_df, rt_df):
    """Align laboratory and real-time data using merge_asof."""
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    # Ensure time columns are datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Drop rows with NaNs in time columns
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort dataframes by time
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Merge using merge_asof
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    # Drop rows where real-time data is completely missing (meaning no match was found)
    rt_cols_to_check = [col for col in rt_df.columns if col != rt_time_col]
    merged_df = merged_df.dropna(subset=rt_cols_to_check, how='all').reset_index(drop=True)

    return merged_df

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Soft Sensing Data Pipeline")
    parser.add_argument("lab_data", help="Path to laboratory data file (.xlsx)")
    parser.add_argument("rt_data", help="Path to real-time data file (.xlsx)")
    parser.add_argument("-o", "--output", default="output.xlsx", help="Path to output file (.xlsx)")

    args = parser.parse_args()

    # Load data
    print(f"Loading data from {args.lab_data} and {args.rt_data}...")
    try:
        lab_data = pd.read_excel(args.lab_data)
        rt_data = pd.read_excel(args.rt_data)
    except Exception as e:
        print(f"Error loading files: {e}")
        exit(1)

    # Align data
    print("Aligning data...")
    merged_df = align_data(lab_data, rt_data)
    print(f"Data aligned. Shape: {merged_df.shape}")

    def split_data(df):
        """Split data chronologically into 70% train, 15% validation, and 15% test."""
        n = len(df)
        train_end = int(n * 0.7)
        val_end = int(n * 0.85)

        train_df = df.iloc[:train_end]
        val_df = df.iloc[train_end:val_end]
        test_df = df.iloc[val_end:]
        return train_df, val_df, test_df

    print("Splitting data into train/val/test...")
    train_df, val_df, test_df = split_data(merged_df)

    def select_features(train_df, target_col):
        """Select features based on Pearson correlation on training data."""
        numeric_train_df = train_df.select_dtypes(include=['number'])
        if target_col not in numeric_train_df.columns:
             raise ValueError(f"Target column '{target_col}' is not numeric or not found.")

        correlations = numeric_train_df.corr()[target_col].abs()
        # Drop the target column from correlation check
        correlations = correlations.drop(target_col, errors='ignore')
        selected_features = correlations[correlations > 0.1].index.tolist()
        return selected_features

    # Assume target column is the last column in lab_data except time column
    lab_time_col = detect_time_column(lab_data)
    lab_cols = [col for col in lab_data.columns if col != lab_time_col]
    target_col = lab_cols[-1]

    print(f"Target column detected as: {target_col}")
    print("Selecting features...")
    selected_features = select_features(train_df, target_col)
    print(f"Selected features ({len(selected_features)}): {selected_features}")

    if len(selected_features) == 0:
        print("Warning: No features selected. Using all available numeric features from real-time data.")
        rt_time_col = detect_time_column(rt_data)
        numeric_cols = train_df.select_dtypes(include=['number']).columns
        selected_features = [col for col in numeric_cols if col not in lab_cols and col != rt_time_col]
        print(f"Fallback selected features ({len(selected_features)}): {selected_features}")

    # Prepare final datasets
    X_train, y_train = train_df[selected_features], train_df[target_col]
    X_val, y_val = val_df[selected_features], val_df[target_col]
    X_test, y_test = test_df[selected_features], test_df[target_col]

    # Fill any remaining NaNs
    X_train = X_train.ffill().bfill().fillna(0)
    X_val = X_val.ffill().bfill().fillna(0)
    X_test = X_test.ffill().bfill().fillna(0)

    # For hyperparameter tuning on val set, we can create a custom combined set or just use a simple train/val split logic
    # We will use PredefinedSplit to strictly use validation set
    from sklearn.model_selection import PredefinedSplit

    # Combine train and val
    X_train_val = pd.concat([X_train, X_val], ignore_index=True)
    y_train_val = pd.concat([y_train, y_val], ignore_index=True)

    # Create test_fold array: -1 for train, 0 for validation
    test_fold = np.concatenate([
        np.full(len(X_train), -1),
        np.full(len(X_val), 0)
    ])
    ps = PredefinedSplit(test_fold)

    print("Training and optimizing SVR model...")
    svr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])

    svr_param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__epsilon': [0.01, 0.1, 0.5],
        'svr__kernel': ['rbf', 'linear']
    }

    svr_search = GridSearchCV(svr_pipeline, svr_param_grid, cv=ps, scoring='neg_root_mean_squared_error')
    svr_search.fit(X_train_val, y_train_val)
    best_svr = svr_search.best_estimator_
    print(f"Best SVR params: {svr_search.best_params_}")

    print("Training and optimizing PLS model...")
    # Number of components cannot exceed number of features or samples
    max_components = min(X_train.shape[1], X_train.shape[0])
    pls_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])

    pls_param_grid = {
        'pls__n_components': range(1, min(10, max_components + 1))
    }

    pls_search = GridSearchCV(pls_pipeline, pls_param_grid, cv=ps, scoring='neg_root_mean_squared_error')
    pls_search.fit(X_train_val, y_train_val)
    best_pls = pls_search.best_estimator_
    print(f"Best PLS params: {pls_search.best_params_}")

    print("Training and optimizing PyTorch LSTM model...")
    # Standardize data for LSTM
    lstm_scaler = StandardScaler()
    X_train_scaled = lstm_scaler.fit_transform(X_train)
    X_val_scaled = lstm_scaler.transform(X_val)
    X_test_scaled = lstm_scaler.transform(X_test)

    def create_sequences(data, target, seq_length):
        xs, ys = [], []
        if len(data) <= seq_length:
             # Fallback if data is too short
             return np.array([data]), np.array([target.iloc[-1]])
        for i in range(len(data) - seq_length):
            x = data[i:(i + seq_length)]
            y = target.iloc[i + seq_length]
            xs.append(x)
            ys.append(y)
        return np.array(xs), np.array(ys)

    class SimpleLSTM(nn.Module):
        def __init__(self, input_size, hidden_size, num_layers=1):
            super(SimpleLSTM, self).__init__()
            self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
            self.fc = nn.Linear(hidden_size, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            out = self.fc(out[:, -1, :])
            return out

    # LSTM hyperparameter grid
    lstm_hidden_sizes = [16, 32]
    lstm_lrs = [0.01, 0.001]
    lstm_seq_lengths = [3, 5]

    best_lstm_model = None
    best_lstm_val_loss = float('inf')
    best_lstm_params = {}
    best_lstm_seq_length = 3

    criterion = nn.MSELoss()

    for seq_length in lstm_seq_lengths:
        X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train, seq_length)
        X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val, seq_length)

        train_dataset = TensorDataset(torch.Tensor(X_train_seq), torch.Tensor(y_train_seq))
        val_dataset = TensorDataset(torch.Tensor(X_val_seq), torch.Tensor(y_val_seq))

        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

        for hidden_size in lstm_hidden_sizes:
            for lr in lstm_lrs:
                model = SimpleLSTM(input_size=X_train_scaled.shape[1], hidden_size=hidden_size)
                optimizer = torch.optim.Adam(model.parameters(), lr=lr)

                # Training loop with early stopping
                patience = 5
                patience_counter = 0
                best_epoch_val_loss = float('inf')
                best_model_state = None

                for epoch in range(50):
                    model.train()
                    for batch_X, batch_y in train_loader:
                        optimizer.zero_grad()
                        outputs = model(batch_X)
                        loss = criterion(outputs.view(-1), batch_y.view(-1))
                        loss.backward()
                        optimizer.step()

                    model.eval()
                    val_loss = 0.0
                    with torch.no_grad():
                        for batch_X, batch_y in val_loader:
                            outputs = model(batch_X)
                            loss = criterion(outputs.view(-1), batch_y.view(-1))
                            val_loss += loss.item() * batch_X.size(0)
                    val_loss /= len(val_dataset)

                    if val_loss < best_epoch_val_loss:
                        best_epoch_val_loss = val_loss
                        best_model_state = copy.deepcopy(model.state_dict())
                        patience_counter = 0
                    else:
                        patience_counter += 1

                    if patience_counter >= patience:
                        break

                if best_epoch_val_loss < best_lstm_val_loss:
                    best_lstm_val_loss = best_epoch_val_loss
                    best_lstm_params = {'hidden_size': hidden_size, 'lr': lr, 'seq_length': seq_length}
                    best_lstm_model = SimpleLSTM(input_size=X_train_scaled.shape[1], hidden_size=hidden_size)
                    best_lstm_model.load_state_dict(best_model_state)
                    best_lstm_seq_length = seq_length

    print(f"Best LSTM params: {best_lstm_params}")

    print("Evaluating models on test set...")
    # SVR prediction
    svr_preds = best_svr.predict(X_test)
    svr_rmse = root_mean_squared_error(y_test, svr_preds)

    # PLS prediction
    pls_preds = best_pls.predict(X_test).flatten()
    pls_rmse = root_mean_squared_error(y_test, pls_preds)

    # LSTM prediction
    X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test, best_lstm_seq_length)
    if len(X_test_seq) > 0:
        best_lstm_model.eval()
        with torch.no_grad():
            lstm_preds_seq = best_lstm_model(torch.Tensor(X_test_seq)).view(-1).numpy()
            lstm_rmse = root_mean_squared_error(y_test_seq, lstm_preds_seq)

        # Pad LSTM predictions with NaNs to match test_df length
        lstm_preds_full = np.full(len(y_test), np.nan)
        lstm_preds_full[best_lstm_seq_length:] = lstm_preds_seq
    else:
        lstm_rmse = np.nan
        lstm_preds_full = np.full(len(y_test), np.nan)

    print(f"Test RMSE - SVR: {svr_rmse:.4f}, PLS: {pls_rmse:.4f}, LSTM: {lstm_rmse:.4f}")

    # Prepare output file
    output_df = test_df.copy()
    output_df['SVR_Prediction'] = svr_preds
    output_df['PLS_Prediction'] = pls_preds
    output_df['LSTM_Prediction'] = lstm_preds_full

    # Create metrics dataframe
    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    print(f"Writing results to {args.output}...")
    with pd.ExcelWriter(args.output, engine='openpyxl') as writer:
        output_df.to_excel(writer, sheet_name='Test_Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Evaluation_Metrics', index=False)

    print("Done!")
