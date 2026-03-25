import argparse
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import GridSearchCV
import torch
import torch.nn as nn
import copy
import warnings
warnings.filterwarnings('ignore')

def detect_time_col(df):
    time_cols = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in time_cols:
            return col
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
    return None

def load_and_align_data(lab_file, rt_file):
    print("Loading data...")
    lab_data = pd.read_excel(lab_file)
    rt_data = pd.read_excel(rt_file)

    lab_time_col = detect_time_col(lab_data)
    rt_time_col = detect_time_col(rt_data)

    if not lab_time_col:
        raise ValueError("Could not auto-detect time column in laboratory data.")
    if not rt_time_col:
        raise ValueError("Could not auto-detect time column in real-time data.")

    print(f"Detected laboratory time column: {lab_time_col}")
    print(f"Detected real-time time column: {rt_time_col}")

    lab_data[lab_time_col] = pd.to_datetime(lab_data[lab_time_col])
    rt_data[rt_time_col] = pd.to_datetime(rt_data[rt_time_col])

    lab_data = lab_data.sort_values(by=lab_time_col).reset_index(drop=True)
    rt_data = rt_data.sort_values(by=rt_time_col).reset_index(drop=True)

    print("Aligning data...")
    aligned_data = pd.merge_asof(lab_data, rt_data, left_on=lab_time_col, right_on=rt_time_col, direction='nearest')

    # Use ffill and bfill directly as per memory instructions
    aligned_data = aligned_data.ffill().bfill()

    return aligned_data, lab_time_col

def select_features(df, target_col):
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in data.")

    print("Selecting features...")
    numeric_df = df.select_dtypes(include=[np.number])
    if target_col not in numeric_df.columns:
         numeric_df[target_col] = df[target_col]

    correlations = numeric_df.corr()[target_col].drop(target_col)
    selected_features = correlations[correlations.abs() > 0.1].index.tolist()

    print(f"Selected {len(selected_features)} features based on Pearson correlation > 0.1")
    return selected_features

def split_data(df, time_col):
    print("Splitting data chronologically (70% train, 15% val, 15% test)...")
    df = df.sort_values(by=time_col).reset_index(drop=True)
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    return train_df, val_df, test_df

def create_sequences(X, y, seq_length=3):
    xs, ys = [], []
    for i in range(len(X) - seq_length):
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length])
    return np.array(xs), np.array(ys)

class SimpleLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=1):
        super(SimpleLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def train_lstm(X_train, y_train, X_val, y_val, input_size, seq_length=3, hidden_size=64, lr=0.01, epochs=100, patience=10):
    model = SimpleLSTM(input_size=input_size, hidden_size=hidden_size)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    X_train_seq, y_train_seq = create_sequences(X_train, y_train, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val, y_val, seq_length)

    # If dataset is too small for sequences, fallback gracefully
    if len(X_train_seq) == 0:
        X_train_seq, y_train_seq = X_train[:, np.newaxis, :], y_train
        X_val_seq, y_val_seq = X_val[:, np.newaxis, :], y_val

    X_train_t = torch.tensor(X_train_seq, dtype=torch.float32)
    y_train_t = torch.tensor(y_train_seq, dtype=torch.float32).unsqueeze(1)
    X_val_t = torch.tensor(X_val_seq, dtype=torch.float32)
    y_val_t = torch.tensor(y_val_seq, dtype=torch.float32).unsqueeze(1)

    best_val_loss = float('inf')
    best_model_weights = copy.deepcopy(model.state_dict())
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train_t)
        loss = criterion(outputs, y_train_t)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_t)
            val_loss = criterion(val_outputs, y_val_t)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_weights = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            break

    model.load_state_dict(best_model_weights)
    return model, best_val_loss.item()

def train_and_evaluate_models(train_df, val_df, test_df, features, target_col):
    X_train, y_train = train_df[features].values, train_df[target_col].values
    X_val, y_val = val_df[features].values, val_df[target_col].values
    X_test, y_test = test_df[features].values, test_df[target_col].values

    metrics = {}
    predictions = pd.DataFrame()

    # 1. SVR
    print("Training SVR...")
    svr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])
    param_grid_svr = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto', 0.1, 1]
    }
    # Predefined Split for GridSearchCV with validation set
    X_train_val = np.vstack((X_train, X_val))
    y_train_val = np.concatenate((y_train, y_val))
    test_fold = np.concatenate(([-1]*len(X_train), [0]*len(X_val)))
    from sklearn.model_selection import PredefinedSplit
    ps = PredefinedSplit(test_fold)

    svr_search = GridSearchCV(svr_pipeline, param_grid_svr, cv=ps, scoring='neg_root_mean_squared_error')
    svr_search.fit(X_train_val, y_train_val)
    best_svr = svr_search.best_estimator_

    y_pred_svr = best_svr.predict(X_test)
    rmse_svr = root_mean_squared_error(y_test, y_pred_svr)
    metrics['SVR'] = rmse_svr
    predictions['SVR_Pred'] = y_pred_svr

    # 2. PLS
    print("Training PLS...")
    pls_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])
    max_comp = min(len(features), len(X_train))
    param_grid_pls = {
        'pls__n_components': range(1, min(10, max_comp) + 1)
    }
    pls_search = GridSearchCV(pls_pipeline, param_grid_pls, cv=ps, scoring='neg_root_mean_squared_error')
    pls_search.fit(X_train_val, y_train_val)
    best_pls = pls_search.best_estimator_

    y_pred_pls = best_pls.predict(X_test).flatten()
    rmse_pls = root_mean_squared_error(y_test, y_pred_pls)
    metrics['PLS'] = rmse_pls
    predictions['PLS_Pred'] = y_pred_pls

    # 3. PyTorch LSTM
    print("Training LSTM with hyperparameter tuning...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # LSTM Hyperparameter optimization (Grid search manually implemented)
    best_lstm_val_loss = float('inf')
    best_lstm = None
    best_seq_length = 3

    lstm_hidden_sizes = [32, 64]
    lstm_learning_rates = [0.01, 0.05]
    lstm_seq_lengths = [3, 5]

    for hs in lstm_hidden_sizes:
        for lr in lstm_learning_rates:
            for sl in lstm_seq_lengths:
                model, val_loss = train_lstm(
                    X_train_scaled, y_train,
                    X_val_scaled, y_val,
                    input_size=len(features),
                    seq_length=sl,
                    hidden_size=hs,
                    lr=lr
                )
                if val_loss < best_lstm_val_loss:
                    best_lstm_val_loss = val_loss
                    best_lstm = model
                    best_seq_length = sl

    print(f"Best LSTM model found with seq_length={best_seq_length}")

    best_lstm.eval()
    with torch.no_grad():
        X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test, best_seq_length)
        # If test set is too small for sequences, fallback to 1-length
        if len(X_test_seq) == 0:
            X_test_seq, y_test_seq = X_test_scaled[:, np.newaxis, :], y_test

        X_test_t = torch.tensor(X_test_seq, dtype=torch.float32)
        y_pred_lstm_seq = best_lstm(X_test_t).numpy().flatten()

    # Adjust y_test and predictions for sequence alignment
    # Length of y_test_seq is len(X_test) - best_seq_length
    padding = [np.nan] * (len(y_test) - len(y_test_seq))
    y_pred_lstm = np.concatenate((padding, y_pred_lstm_seq))

    # Only calculate RMSE on non-NaN values
    valid_idx = ~np.isnan(y_pred_lstm)
    rmse_lstm = root_mean_squared_error(y_test[valid_idx], y_pred_lstm[valid_idx])

    metrics['LSTM'] = rmse_lstm
    predictions['LSTM_Pred'] = y_pred_lstm
    predictions['Actual'] = y_test

    return metrics, predictions

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Pipeline")
    parser.add_argument("lab_data", help="Path to laboratory data file (xlsx)")
    parser.add_argument("rt_data", help="Path to real-time data file (xlsx)")
    parser.add_argument("target_col", nargs="?", default="target", help="Target column name (default: 'target')")
    parser.add_argument("-o", "--output", required=True, help="Path to output file (xlsx)")

    args = parser.parse_args()

    try:
        aligned_data, time_col = load_and_align_data(args.lab_data, args.rt_data)

        # Sort and split data (70% train, 15% val, 15% test) BEFORE feature selection
        aligned_data = aligned_data.sort_values(by=time_col).reset_index(drop=True)
        n = len(aligned_data)
        train_end = int(n * 0.7)
        val_end = int(n * 0.85)

        train_df = aligned_data.iloc[:train_end]
        val_df = aligned_data.iloc[train_end:val_end]
        test_df = aligned_data.iloc[val_end:]

        # Feature selection using ONLY the training data
        features = select_features(train_df, args.target_col)
        if not features:
            raise ValueError("No features selected based on correlation.")

        metrics, predictions = train_and_evaluate_models(train_df, val_df, test_df, features, args.target_col)

        print("Saving results to Excel...")
        with pd.ExcelWriter(args.output, engine='openpyxl') as writer:
            aligned_data.to_excel(writer, sheet_name='Aligned_Data', index=False)
            predictions.to_excel(writer, sheet_name='Predictions', index=False)

            metrics_df = pd.DataFrame(list(metrics.items()), columns=['Model', 'RMSE'])
            metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

        print("Pipeline complete!")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
