import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, ParameterGrid
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import copy

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

def select_features(df, target_col, threshold=0.1):
    """
    Selects variables from aligned data based on their Pearson correlation with the target variable.
    """
    numeric_df = df.select_dtypes(include=[np.number])
    correlations = numeric_df.corr()[target_col].abs()

    # Drop the target column from the correlation series
    correlations = correlations.drop(labels=[target_col])

    # Select features above the threshold
    selected_features = correlations[correlations > threshold].index.tolist()

    print(f"Selected {len(selected_features)} features based on correlation threshold {threshold}.")
    print(f"Features: {selected_features}")

    return selected_features

def split_data(df, feature_cols, target_col, train_ratio=0.7, val_ratio=0.15):
    """
    Splits the data chronologically into Train, Validation, and Test sets.
    """
    test_ratio = 1.0 - train_ratio - val_ratio

    n_total = len(df)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    # Chronological split
    train_df = df.iloc[:n_train]
    val_df = df.iloc[n_train:n_train+n_val]
    test_df = df.iloc[n_train+n_val:]

    X_train, y_train = train_df[feature_cols].values, train_df[target_col].values
    X_val, y_val = val_df[feature_cols].values, val_df[target_col].values
    X_test, y_test = test_df[feature_cols].values, test_df[target_col].values

    print(f"Data split chronologically: Train ({len(X_train)}), Val ({len(X_val)}), Test ({len(X_test)})")

    return (X_train, y_train), (X_val, y_val), (X_test, y_test), test_df

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x shape: (batch_size, seq_len, input_size)
        out, _ = self.lstm(x)
        # We want the output from the last time step
        out = self.fc(out[:, -1, :])
        return out

def train_lstm(X_train, y_train, X_val, y_val, input_size):
    """
    Train a PyTorch LSTM model, optimizing parameters and using early stopping.
    """
    print("\n--- Training LSTM ---")

    # We treat each row as a sequence of length 1 for simplicity in this general framework,
    # as soft sensing can be modeled row-by-row if no explicit sequence length is provided.
    X_train_seq = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1)
    y_train_seq = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)

    X_val_seq = torch.tensor(X_val, dtype=torch.float32).unsqueeze(1)
    y_val_seq = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)

    # Hyperparameter grid
    hidden_sizes = [16, 32, 64]
    learning_rates = [0.01, 0.001]

    best_rmse = float('inf')
    best_model_state = None
    best_params = {}

    for hidden_size in hidden_sizes:
        for lr in learning_rates:
            model = LSTMModel(input_size=input_size, hidden_size=hidden_size)
            criterion = nn.MSELoss()
            optimizer = optim.Adam(model.parameters(), lr=lr)

            epochs = 100
            patience = 10
            epochs_no_improve = 0

            min_val_loss = float('inf')
            current_best_state = None

            for epoch in range(epochs):
                model.train()
                optimizer.zero_grad()
                outputs = model(X_train_seq)
                loss = criterion(outputs, y_train_seq)
                loss.backward()
                optimizer.step()

                # Validation
                model.eval()
                with torch.no_grad():
                    val_outputs = model(X_val_seq)
                    val_loss = criterion(val_outputs, y_val_seq).item()

                if val_loss < min_val_loss:
                    min_val_loss = val_loss
                    epochs_no_improve = 0
                    current_best_state = copy.deepcopy(model.state_dict())
                else:
                    epochs_no_improve += 1

                if epochs_no_improve == patience:
                    break

            val_rmse = np.sqrt(min_val_loss)
            print(f"LSTM (hidden={hidden_size}, lr={lr}) - Val RMSE: {val_rmse:.4f}")

            if val_rmse < best_rmse:
                best_rmse = val_rmse
                best_model_state = current_best_state
                best_params = {'hidden_size': hidden_size, 'lr': lr}

    print(f"Best LSTM params: {best_params}, Val RMSE: {best_rmse:.4f}")

    best_model = LSTMModel(input_size=input_size, hidden_size=best_params['hidden_size'])
    best_model.load_state_dict(best_model_state)
    best_model.eval()

    return best_model

def train_svr(X_train, y_train, X_val, y_val):
    print("\n--- Training SVR ---")

    param_grid = {
        'C': [0.1, 1, 10],
        'gamma': ['scale', 'auto', 0.1, 0.01],
        'epsilon': [0.01, 0.1, 0.2]
    }

    best_rmse = float('inf')
    best_model = None
    best_params = {}

    for params in ParameterGrid(param_grid):
        model = SVR(**params)
        model.fit(X_train, y_train)

        val_preds = model.predict(X_val)
        val_rmse = np.sqrt(mean_squared_error(y_val, val_preds))

        if val_rmse < best_rmse:
            best_rmse = val_rmse
            best_model = model
            best_params = params

    print(f"Best SVR params: {best_params}, Val RMSE: {best_rmse:.4f}")
    return best_model

def train_pls(X_train, y_train, X_val, y_val, max_components):
    print("\n--- Training PLS ---")

    max_comp = min(max_components, X_train.shape[1], 10) # limit to max 10 or features count
    n_components_list = range(1, max_comp + 1)

    best_rmse = float('inf')
    best_model = None
    best_params = {}

    for n_comp in n_components_list:
        model = PLSRegression(n_components=n_comp)
        model.fit(X_train, y_train)

        val_preds = model.predict(X_val)
        val_rmse = np.sqrt(mean_squared_error(y_val, val_preds))

        if val_rmse < best_rmse:
            best_rmse = val_rmse
            best_model = model
            best_params = {'n_components': n_comp}

    print(f"Best PLS params: {best_params}, Val RMSE: {best_rmse:.4f}")
    return best_model

def evaluate_models(models, X_test, y_test, test_df, target_col, output_path):
    print("\n--- Evaluating Models on Test Set ---")

    results_df = pd.DataFrame({
        'True_Value': y_test
    })

    rmses = {}

    for name, model in models.items():
        if name == 'LSTM':
            X_test_seq = torch.tensor(X_test, dtype=torch.float32).unsqueeze(1)
            with torch.no_grad():
                preds = model(X_test_seq).numpy().flatten()
        else:
            preds = model.predict(X_test).flatten()

        rmse = np.sqrt(mean_squared_error(y_test, preds))
        rmses[name] = rmse
        print(f"{name} Test RMSE: {rmse:.4f}")

        results_df[f'{name}_Prediction'] = preds

    print("\nTest set results Summary:")
    for name, rmse in rmses.items():
        print(f"  - {name}: {rmse:.4f}")

    print(f"\nSaving predictions to {output_path}...")

    # Merge back original timestamps and unscaled true values if needed,
    # but here we just export the results_df for simplicity
    results_df.to_excel(output_path, index=False)
    print("Save complete.")

    return rmses

def run_modeling_pipeline(aligned_df, target_col, output_path):
    # 1. Feature Selection
    feature_cols = select_features(aligned_df, target_col)

    if not feature_cols:
        raise ValueError("No features selected. Try lowering the correlation threshold.")

    # Drop rows with NaNs in selected features or target
    aligned_df = aligned_df.dropna(subset=feature_cols + [target_col])

    # 2. Data Splitting
    train_data, val_data, test_data, test_df = split_data(aligned_df, feature_cols, target_col)
    X_train, y_train = train_data
    X_val, y_val = val_data
    X_test, y_test = test_data

    # Scale Data
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train_scaled = scaler_X.fit_transform(X_train)
    X_val_scaled = scaler_X.transform(X_val)
    X_test_scaled = scaler_X.transform(X_test)

    # Scale Y (optional but good practice for SVR/LSTM)
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
    y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1)).flatten()
    # Note: we test on unscaled Y, but for training, we use scaled Y

    # 3. Model Training & Hyperparameter Optimization
    models = {}

    models['SVR'] = train_svr(X_train_scaled, y_train_scaled, X_val_scaled, y_val_scaled)
    models['PLS'] = train_pls(X_train_scaled, y_train_scaled, X_val_scaled, y_val_scaled, max_components=len(feature_cols))
    models['LSTM'] = train_lstm(X_train_scaled, y_train_scaled, X_val_scaled, y_val_scaled, input_size=len(feature_cols))

    # 4. Evaluation (need to inverse_transform predictions to compare with true unscaled y_test)
    print("\n--- Evaluating Models on Test Set ---")
    results_df = pd.DataFrame({'True_Value': y_test})
    rmses = {}

    for name, model in models.items():
        if name == 'LSTM':
            X_test_seq = torch.tensor(X_test_scaled, dtype=torch.float32).unsqueeze(1)
            with torch.no_grad():
                preds_scaled = model(X_test_seq).numpy().flatten()
        else:
            preds_scaled = model.predict(X_test_scaled).flatten()

        preds = scaler_y.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()

        rmse = np.sqrt(mean_squared_error(y_test, preds))
        rmses[name] = rmse
        print(f"{name} Test RMSE: {rmse:.4f}")

        results_df[f'{name}_Prediction'] = preds

    print(f"\nSaving predictions to {output_path}...")
    results_df.to_excel(output_path, index=False)
    print("Save complete.")

    return models, rmses
