import argparse
import pandas as pd
import numpy as np
import copy
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

def find_time_column(df):
    """Automatically find the time column in a dataframe."""
    time_keywords = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']

    # Check for datetime dtype first
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check keywords in column names (case insensitive)
    for col in df.columns:
        col_lower = str(col).lower()
        if any(keyword in col_lower for keyword in time_keywords):
            # Attempt to convert to datetime to verify
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except Exception:
                continue
    return None

def align_data(lab_file, rt_file):
    """Align laboratory and real-time data using pandas.merge_asof."""
    print("Loading data...")
    lab_df = pd.read_excel(lab_file)
    rt_df = pd.read_excel(rt_file)

    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    if not lab_time_col:
        raise ValueError(f"Could not automatically detect time column in {lab_file}")
    if not rt_time_col:
        raise ValueError(f"Could not automatically detect time column in {rt_file}")

    print(f"Detected time columns: Lab -> '{lab_time_col}', RT -> '{rt_time_col}'")

    # Sort dataframes by time before merging
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    print("Aligning data...")
    aligned_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='nearest'
    )

    print("Imputing missing values...")
    aligned_df = aligned_df.ffill().bfill()

    return aligned_df

def select_features(df, target_col):
    """Select features based on Pearson correlation with the target variable."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in aligned data.")

    # Strictly include numeric columns only
    numeric_df = df.select_dtypes(include=[np.number])

    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column '{target_col}' is not numeric.")

    print(f"Selecting features correlated with '{target_col}'...")
    correlations = numeric_df.corr()[target_col]

    # Select features with absolute correlation > 0.1
    # Drop the target column itself from features
    selected_features = correlations[
        (correlations.abs() > 0.1) & (correlations.index != target_col)
    ].index.tolist()

    print(f"Selected {len(selected_features)} features based on correlation > 0.1")
    return selected_features, numeric_df

def split_data(X, y):
    """Split data sequentially into 70% train, 15% validation, and 15% test."""
    n = len(X)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)

def train_evaluate_svr(X_train, y_train, X_val, y_val, X_test, y_test):
    print("Training SVR...")
    # Predefined CV parameter grid
    param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto', 0.1, 1]
    }

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR())
    ])

    # Manual grid search using validation set
    best_score = float('inf')
    best_model = None

    for C in param_grid['svr__C']:
        for gamma in param_grid['svr__gamma']:
            pipeline.set_params(svr__C=C, svr__gamma=gamma)
            pipeline.fit(X_train, y_train)
            val_preds = pipeline.predict(X_val)
            val_rmse = np.sqrt(mean_squared_error(y_val, val_preds))

            if val_rmse < best_score:
                best_score = val_rmse
                best_model = copy.deepcopy(pipeline)

    # Evaluate on test set
    test_preds = best_model.predict(X_test)
    test_rmse = np.sqrt(mean_squared_error(y_test, test_preds))
    print(f"SVR Test RMSE: {test_rmse:.4f}")

    return test_preds, test_rmse

def train_evaluate_pls(X_train, y_train, X_val, y_val, X_test, y_test):
    print("Training PLS...")
    max_comp = min(X_train.shape[1], 10) # limit max components
    if max_comp < 1:
        max_comp = 1

    best_score = float('inf')
    best_model = None

    for n_components in range(1, max_comp + 1):
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('pls', PLSRegression(n_components=n_components))
        ])

        pipeline.fit(X_train, y_train)
        val_preds = pipeline.predict(X_val).flatten()
        val_rmse = np.sqrt(mean_squared_error(y_val, val_preds))

        if val_rmse < best_score:
            best_score = val_rmse
            best_model = copy.deepcopy(pipeline)

    # Evaluate on test set
    test_preds = best_model.predict(X_test).flatten()
    test_rmse = np.sqrt(mean_squared_error(y_test, test_preds))
    print(f"PLS Test RMSE: {test_rmse:.4f}")

    return test_preds, test_rmse

class PyTorchLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=2):
        super(PyTorchLSTM, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def train_evaluate_lstm(X_train, y_train, X_val, y_val, X_test, y_test):
    print("Training LSTM...")

    # Scale inputs
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # Reshape for LSTM: (batch, seq_len, features) - we treat each step as seq_len 1 for simplicity if not windowed
    # or just passing features as sequence length 1.
    X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32).unsqueeze(1)
    y_train_t = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1)

    X_val_t = torch.tensor(X_val_scaled, dtype=torch.float32).unsqueeze(1)
    y_val_t = torch.tensor(y_val.values, dtype=torch.float32).unsqueeze(1)

    X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32).unsqueeze(1)
    y_test_t = torch.tensor(y_test.values, dtype=torch.float32).unsqueeze(1)

    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)

    model = PyTorchLSTM(input_dim=X_train.shape[1])
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    best_val_loss = float('inf')
    best_model_state = None
    patience = 10
    epochs_no_improve = 0

    epochs = 100
    for epoch in range(epochs):
        model.train()
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

        # Validation
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_t)
            val_loss = criterion(val_outputs, y_val_t).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                # Early stopping
                break

    # Load best model
    if best_model_state:
        model.load_state_dict(best_model_state)

    model.eval()
    with torch.no_grad():
        test_preds_t = model(X_test_t)

    test_preds = test_preds_t.squeeze().numpy()
    test_rmse = np.sqrt(mean_squared_error(y_test, test_preds))
    print(f"LSTM Test RMSE: {test_rmse:.4f}")

    return test_preds, test_rmse


def main():
    parser = argparse.ArgumentParser(description="Soft sensing data alignment and modeling tool.")
    parser.add_argument("lab_data_file", help="Path to laboratory data Excel file")
    parser.add_argument("rt_data_file", help="Path to real-time data Excel file")
    parser.add_argument("target_col", nargs='?', help="Target column name")
    parser.add_argument("-o", "--output", required=True, help="Path to output Excel file")

    args = parser.parse_args()

    aligned_df = align_data(args.lab_data_file, args.rt_data_file)

    if args.target_col:
        selected_features, numeric_df = select_features(aligned_df, args.target_col)

        if len(selected_features) == 0:
            print("No suitable features found with correlation > 0.1.")
            return

        X = numeric_df[selected_features]
        y = numeric_df[args.target_col]

        print(f"Splitting data... Total samples: {len(X)}")
        (X_train, y_train), (X_val, y_val), (X_test, y_test) = split_data(X, y)
        print(f"Train samples: {len(X_train)}, Validation samples: {len(X_val)}, Test samples: {len(X_test)}")

        svr_preds, svr_rmse = train_evaluate_svr(X_train, y_train, X_val, y_val, X_test, y_test)
        pls_preds, pls_rmse = train_evaluate_pls(X_train, y_train, X_val, y_val, X_test, y_test)
        lstm_preds, lstm_rmse = train_evaluate_lstm(X_train, y_train, X_val, y_val, X_test, y_test)

        # Create Predictions DataFrame
        preds_df = pd.DataFrame({
            'Actual': y_test.values,
            'SVR_Prediction': svr_preds,
            'PLS_Prediction': pls_preds,
            'LSTM_Prediction': lstm_preds
        })

        # Create Metrics DataFrame
        metrics_df = pd.DataFrame({
            'Model': ['SVR', 'PLS', 'LSTM'],
            'RMSE': [svr_rmse, pls_rmse, lstm_rmse]
        })

        print("Saving results...")
        with pd.ExcelWriter(args.output, engine='openpyxl') as writer:
            aligned_df.to_excel(writer, sheet_name='Aligned_Data', index=False)
            preds_df.to_excel(writer, sheet_name='Predictions', index=False)
            metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

        print(f"Saved results to {args.output}")

    else:
        print("No target column provided. Only alignment will be performed.")
        # Just save aligned data if no target is provided
        aligned_df.to_excel(args.output, index=False, sheet_name='Aligned_Data')
        print(f"Saved aligned data to {args.output}")

if __name__ == "__main__":
    main()
