import argparse
import pandas as pd
import numpy as np
import copy
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import ParameterGrid
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

def find_time_column(df):
    time_keywords = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
        if isinstance(col, str) and any(keyword in col.lower() for keyword in time_keywords):
            return col
    return None

def load_and_align_data(lab_file, rt_file):
    # Load data
    lab_df = pd.read_excel(lab_file)
    rt_df = pd.read_excel(rt_file)

    # Find time columns
    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    if not lab_time_col:
        raise ValueError("Could not find time column in laboratory data.")
    if not rt_time_col:
        raise ValueError("Could not find time column in real-time data.")

    # Convert to datetime if not already
    if not pd.api.types.is_datetime64_any_dtype(lab_df[lab_time_col]):
        lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    if not pd.api.types.is_datetime64_any_dtype(rt_df[rt_time_col]):
        rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort by time
    lab_df = lab_df.sort_values(by=lab_time_col).reset_index(drop=True)
    rt_df = rt_df.sort_values(by=rt_time_col).reset_index(drop=True)

    # Ensure time columns have the same name for merge_asof
    rt_df = rt_df.rename(columns={rt_time_col: lab_time_col})

    # Align data: lab_df is left (base), rt_df is right
    aligned_df = pd.merge_asof(lab_df, rt_df, on=lab_time_col, direction='nearest')

    # Drop rows with NaN values resulting from merge
    aligned_df = aligned_df.dropna()

    return aligned_df, lab_time_col

def feature_selection(df, target_col, time_col, threshold=0.1):
    """Filter features based on Pearson correlation with target variable."""
    # Filter for numeric columns only, excluding time and target
    numeric_df = df.select_dtypes(include=[np.number])
    feature_cols = [col for col in numeric_df.columns if col not in [time_col, target_col]]

    # Calculate correlations
    correlations = {}
    for col in feature_cols:
        # Calculate Pearson correlation, dropping NaNs for the pair
        corr = df[col].corr(df[target_col])
        correlations[col] = corr

    # Select features with absolute correlation above threshold
    selected_features = [col for col, corr in correlations.items() if abs(corr) >= threshold and not np.isnan(corr)]

    # If no features selected, just use top 5 correlated features
    if not selected_features and feature_cols:
        sorted_features = sorted(correlations.items(), key=lambda x: abs(x[1]) if not np.isnan(x[1]) else 0, reverse=True)
        selected_features = [col for col, _ in sorted_features[:5]]

    print(f"Selected {len(selected_features)} features out of {len(feature_cols)}.")
    return selected_features, correlations

def sequential_split(df, feature_cols, target_col, train_ratio=0.7, val_ratio=0.15):
    """Split data sequentially into train, val, test sets."""
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    X_train = train_df[feature_cols].values
    y_train = train_df[target_col].values

    X_val = val_df[feature_cols].values
    y_val = val_df[target_col].values

    X_test = test_df[feature_cols].values
    y_test = test_df[target_col].values

    return (X_train, y_train), (X_val, y_val), (X_test, y_test), test_df

def train_svr(X_train, y_train, X_val, y_val):
    print("Training SVR...")
    param_grid = {
        'svr__C': [0.1, 1.0, 10.0],
        'svr__gamma': ['scale', 'auto', 0.1, 0.01],
        'svr__epsilon': [0.01, 0.1, 0.2]
    }

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR(kernel='rbf'))
    ])

    best_score = float('inf')
    best_model = None

    for params in ParameterGrid(param_grid):
        pipeline.set_params(**params)
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_val)
        rmse = np.sqrt(np.mean((preds - y_val)**2))
        if rmse < best_score:
            best_score = rmse
            best_model = copy.deepcopy(pipeline)

    print(f"Best SVR Validation RMSE: {best_score:.4f}")
    return best_model

def train_pls(X_train, y_train, X_val, y_val):
    print("Training PLS...")
    max_components = min(X_train.shape[1], 10)
    param_grid = {
        'pls__n_components': range(1, max_components + 1)
    }

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression())
    ])

    best_score = float('inf')
    best_model = None

    for params in ParameterGrid(param_grid):
        pipeline.set_params(**params)
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_val).flatten()
        rmse = np.sqrt(np.mean((preds - y_val)**2))
        if rmse < best_score:
            best_score = rmse
            best_model = copy.deepcopy(pipeline)

    print(f"Best PLS Validation RMSE: {best_score:.4f}")
    return best_model

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x is expected to be [batch, seq_len, features]
        # For simplicity in this non-sequence based split, we treat each sample as sequence of length 1
        if len(x.shape) == 2:
            x = x.unsqueeze(1)
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def train_lstm(X_train, y_train, X_val, y_val, epochs=100, batch_size=32, patience=10):
    print("Training PyTorch LSTM...")
    # Scale data
    scaler_X = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_val_scaled = scaler_X.transform(X_val)

    # Convert to tensors
    X_train_tensor = torch.FloatTensor(X_train_scaled)
    y_train_tensor = torch.FloatTensor(y_train.copy()).view(-1, 1)
    X_val_tensor = torch.FloatTensor(X_val_scaled)
    y_val_tensor = torch.FloatTensor(y_val.copy()).view(-1, 1)

    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    param_grid = [
        {'hidden_size': 32, 'lr': 0.001},
        {'hidden_size': 64, 'lr': 0.001},
        {'hidden_size': 32, 'lr': 0.01}
    ]

    best_overall_val_loss = float('inf')
    best_overall_model_state = None
    best_overall_model = None
    best_params = None

    criterion = nn.MSELoss()

    for params in param_grid:
        hidden_size = params['hidden_size']
        lr = params['lr']

        model = LSTMModel(input_size=X_train.shape[1], hidden_size=hidden_size)
        optimizer = optim.Adam(model.parameters(), lr=lr)

        best_val_loss = float('inf')
        best_model_state = None
        patience_counter = 0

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
                val_outputs = model(X_val_tensor)
                val_loss = criterion(val_outputs, y_val_tensor).item()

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
            best_overall_model = model
            best_params = params

    print(f"Best LSTM params: {best_params}")
    # Load best model
    if best_overall_model_state:
        best_overall_model.load_state_dict(best_overall_model_state)

    print(f"Best LSTM Validation RMSE: {np.sqrt(best_overall_val_loss):.4f}")

    # Wrap in a prediction function structure
    class LSTMWrapper:
        def __init__(self, model, scaler):
            self.model = model
            self.scaler = scaler

        def predict(self, X):
            self.model.eval()
            X_scaled = self.scaler.transform(X)
            X_tensor = torch.FloatTensor(X_scaled)
            with torch.no_grad():
                preds = self.model(X_tensor).numpy().flatten()
            return preds

    return LSTMWrapper(best_overall_model, scaler_X)

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Pipeline")
    parser.add_argument("lab_data_file", help="Path to laboratory data Excel file")
    parser.add_argument("rt_data_file", help="Path to real-time data Excel file")
    parser.add_argument("target_col", nargs="?", default=None, help="Target column name")
    parser.add_argument("-o", "--output", dest="output_file", required=True, help="Path to output Excel file")

    args = parser.parse_args()

    print(f"Loading and aligning data from {args.lab_data_file} and {args.rt_data_file}...")
    try:
        aligned_df, time_col = load_and_align_data(args.lab_data_file, args.rt_data_file)
        print(f"Data aligned successfully. Shape: {aligned_df.shape}")

        target_col = args.target_col
        if target_col is None:
            # Try to infer target col if not provided - assuming it's the last column of lab_df
            # For simplicity, if not provided, we can just use the last column of lab_df that isn't the time col
            lab_cols = list(pd.read_excel(args.lab_data_file, nrows=1).columns)
            lab_cols.remove(time_col)
            if lab_cols:
                target_col = lab_cols[-1]
            else:
                 raise ValueError("Could not infer target column.")
            print(f"Target column not provided. Inferred as: {target_col}")

        if target_col not in aligned_df.columns:
            raise ValueError(f"Target column '{target_col}' not found in aligned data.")

        # Feature Selection
        print("Performing feature selection...")
        selected_features, _ = feature_selection(aligned_df, target_col, time_col)

        if not selected_features:
            raise ValueError("No features selected for modeling.")

        # Data Splitting
        print("Splitting data into train, validation, and test sets...")
        (X_train, y_train), (X_val, y_val), (X_test, y_test), test_df = sequential_split(
            aligned_df, selected_features, target_col
        )
        print(f"Train size: {len(X_train)}, Val size: {len(X_val)}, Test size: {len(X_test)}")

        # Model Training & Optimization
        models = {}
        models['SVR'] = train_svr(X_train, y_train, X_val, y_val)
        models['PLS'] = train_pls(X_train, y_train, X_val, y_val)
        models['LSTM'] = train_lstm(X_train, y_train, X_val, y_val)

        # Evaluation
        print("Evaluating models on test set...")
        results = {}
        predictions = {'Actual': y_test}

        for name, model in models.items():
            if name == 'PLS':
                preds = model.predict(X_test).flatten()
            else:
                preds = model.predict(X_test)
            rmse = np.sqrt(np.mean((preds - y_test)**2))
            results[name] = rmse
            predictions[f'{name}_Predict'] = preds
            print(f"{name} Test RMSE: {rmse:.4f}")

        # Export to Excel
        print(f"Exporting results to {args.output_file}...")
        with pd.ExcelWriter(args.output_file) as writer:
            # Predictions sheet
            pred_df = pd.DataFrame(predictions)
            pred_df.to_excel(writer, sheet_name='Test_Predictions', index=False)

            # Metrics sheet
            metrics_df = pd.DataFrame(list(results.items()), columns=['Model', 'Test_RMSE'])
            metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

            # Selected features sheet
            features_df = pd.DataFrame({
                'Selected_Features': selected_features
            })
            features_df.to_excel(writer, sheet_name='Selected_Features', index=False)

        print("Done!")

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return

if __name__ == "__main__":
    main()
