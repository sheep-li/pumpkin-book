import argparse
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import root_mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.optimizers import Adam
import tensorflow as tf
tf.get_logger().setLevel('ERROR')

def find_timestamp_column(df):
    """Finds the first column that appears to contain datetime data."""
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Try parsing strings to datetime to find timestamp column
    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                pd.to_datetime(df[col].iloc[:5])
                return col
            except (ValueError, TypeError):
                pass
    return None

def align_data(lab_df, rt_df, lab_ts_col, rt_ts_col):
    """Aligns lab data and real-time data using closest timestamps."""
    # Ensure datetime type
    lab_df[lab_ts_col] = pd.to_datetime(lab_df[lab_ts_col])
    rt_df[rt_ts_col] = pd.to_datetime(rt_df[rt_ts_col])

    # Sort by timestamp
    lab_df = lab_df.sort_values(by=lab_ts_col)
    rt_df = rt_df.sort_values(by=rt_ts_col)

    # Merge asof
    # For each lab timestamp, find the closest previous real-time timestamp
    aligned_df = pd.merge_asof(lab_df, rt_df, left_on=lab_ts_col, right_on=rt_ts_col, direction='backward')
    return aligned_df

def main():
    parser = argparse.ArgumentParser(description='Soft Sensing Data Pipeline')
    parser.add_argument('lab_data_file', type=str, help='Path to lab data file (.xlsx)')
    parser.add_argument('rt_data_file', type=str, help='Path to real-time data file (.xlsx)')
    parser.add_argument('target_col', type=str, help='Name of the target column in lab data')
    parser.add_argument('-o', '--output', type=str, required=True, help='Path to output file (.xlsx)')

    args = parser.parse_args()

    # 1. Load Data
    print(f"Loading data from {args.lab_data_file} and {args.rt_data_file}...")
    try:
        lab_df = pd.read_excel(args.lab_data_file)
        rt_df = pd.read_excel(args.rt_data_file)
    except Exception as e:
        print(f"Error reading excel files: {e}")
        return

    # 2. Identify Timestamp Columns
    lab_ts_col = find_timestamp_column(lab_df)
    rt_ts_col = find_timestamp_column(rt_df)

    if not lab_ts_col:
        print("Could not automatically identify timestamp column in lab data.")
        return
    if not rt_ts_col:
        print("Could not automatically identify timestamp column in real-time data.")
        return

    print(f"Identified Lab TS column: {lab_ts_col}, RT TS column: {rt_ts_col}")

    if args.target_col not in lab_df.columns:
        print(f"Error: Target column '{args.target_col}' not found in lab data.")
        return

    # 3. Data Alignment
    print("Aligning data...")
    aligned_df = align_data(lab_df, rt_df, lab_ts_col, rt_ts_col)

    # Drop rows where target is missing
    aligned_df = aligned_df.dropna(subset=[args.target_col])

    print(f"Aligned data shape: {aligned_df.shape}")

    # 4. Correlation-based Variable Selection
    print("Selecting variables based on correlation...")

    # Find numeric columns from real-time data
    rt_numeric_cols = rt_df.select_dtypes(include=[np.number]).columns.tolist()
    if rt_ts_col in rt_numeric_cols:
        rt_numeric_cols.remove(rt_ts_col)

    correlations = {}
    for col in rt_numeric_cols:
        if col in aligned_df.columns:
            # Handle potential missing values in correlation computation
            valid_idx = aligned_df[col].notna() & aligned_df[args.target_col].notna()
            if valid_idx.sum() > 0:
                corr = np.corrcoef(aligned_df.loc[valid_idx, col], aligned_df.loc[valid_idx, args.target_col])[0, 1]
                if not np.isnan(corr):
                    correlations[col] = abs(corr)

    # Select variables with correlation > 0.1 (or top N)
    selected_vars = [col for col, corr in correlations.items() if corr > 0.1]

    if not selected_vars:
        print("Warning: No variables with correlation > 0.1. Selecting top 5 most correlated variables.")
        # Sort by correlation descending
        sorted_vars = sorted(correlations.items(), key=lambda x: x[1], reverse=True)
        selected_vars = [col for col, _ in sorted_vars[:5]]

    print(f"Selected {len(selected_vars)} variables: {selected_vars}")

    # 5. Data Splitting (Chronological)
    print("Splitting data into train/val/test...")

    # Fill missing values if any remain (e.g. forward fill, then backward fill)
    data = aligned_df[[args.target_col] + selected_vars].copy()
    data = data.ffill().bfill()

    X = data[selected_vars].values
    y = data[args.target_col].values

    n_samples = len(data)
    train_end = int(n_samples * 0.7)
    val_end = int(n_samples * 0.85)

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    print(f"Train size: {len(X_train)}, Val size: {len(X_val)}, Test size: {len(X_test)}")

    # 6. Standardization
    print("Standardizing features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # 7. Model Training and Hyperparameter Optimization

    # --- PLS ---
    print("Optimizing PLS...")
    best_pls_score = float('inf')
    best_pls_model = None
    best_n_components = 1

    max_components = min(10, X_train_scaled.shape[1])
    for n_comp in range(1, max_components + 1):
        pls = PLSRegression(n_components=n_comp)
        pls.fit(X_train_scaled, y_train)
        preds = pls.predict(X_val_scaled).flatten()
        rmse = root_mean_squared_error(y_val, preds)

        if rmse < best_pls_score:
            best_pls_score = rmse
            best_pls_model = pls
            best_n_components = n_comp

    print(f"Best PLS components: {best_n_components}, Val RMSE: {best_pls_score:.4f}")

    # --- SVR ---
    print("Optimizing SVR...")
    best_svr_score = float('inf')
    best_svr_model = None
    best_svr_params = {}

    C_params = [0.1, 1.0, 10.0]
    gamma_params = ['scale', 'auto']
    epsilon_params = [0.01, 0.1, 0.5]

    for C in C_params:
        for gamma in gamma_params:
            for epsilon in epsilon_params:
                svr = SVR(C=C, gamma=gamma, epsilon=epsilon)
                svr.fit(X_train_scaled, y_train)
                preds = svr.predict(X_val_scaled)
                rmse = root_mean_squared_error(y_val, preds)

                if rmse < best_svr_score:
                    best_svr_score = rmse
                    best_svr_model = svr
                    best_svr_params = {'C': C, 'gamma': gamma, 'epsilon': epsilon}

    print(f"Best SVR params: {best_svr_params}, Val RMSE: {best_svr_score:.4f}")

    # --- LSTM ---
    print("Optimizing LSTM...")

    # Reshape for LSTM [samples, time steps, features]
    # Here we treat each row as a sequence of length 1 for simplicity of alignment,
    # or you could create sliding windows. We'll use sequence length 1 here.
    X_train_lstm = X_train_scaled.reshape((X_train_scaled.shape[0], 1, X_train_scaled.shape[1]))
    X_val_lstm = X_val_scaled.reshape((X_val_scaled.shape[0], 1, X_val_scaled.shape[1]))
    X_test_lstm = X_test_scaled.reshape((X_test_scaled.shape[0], 1, X_test_scaled.shape[1]))

    best_lstm_score = float('inf')
    best_lstm_model = None
    best_lstm_params = {}

    lstm_units = [16, 32]
    learning_rates = [0.01, 0.001]

    from tensorflow.keras.layers import Input

    for units in lstm_units:
        for lr in learning_rates:
            model = Sequential([
                Input(shape=(1, X_train_scaled.shape[1])),
                LSTM(units),
                Dense(1)
            ])
            model.compile(optimizer=Adam(learning_rate=lr), loss='mse')

            # Simple early stopping could be added, but we'll run for fixed epochs
            model.fit(X_train_lstm, y_train, epochs=20, batch_size=32, verbose=0,
                      validation_data=(X_val_lstm, y_val))

            preds = model.predict(X_val_lstm, verbose=0).flatten()
            rmse = root_mean_squared_error(y_val, preds)

            if rmse < best_lstm_score:
                best_lstm_score = rmse
                best_lstm_model = model
                best_lstm_params = {'units': units, 'lr': lr}

    print(f"Best LSTM params: {best_lstm_params}, Val RMSE: {best_lstm_score:.4f}")

    # 8. Evaluation on Test Set
    print("Evaluating best models on test set...")

    pls_test_preds = best_pls_model.predict(X_test_scaled).flatten()
    pls_test_rmse = root_mean_squared_error(y_test, pls_test_preds)

    svr_test_preds = best_svr_model.predict(X_test_scaled)
    svr_test_rmse = root_mean_squared_error(y_test, svr_test_preds)

    lstm_test_preds = best_lstm_model.predict(X_test_lstm, verbose=0).flatten()
    lstm_test_rmse = root_mean_squared_error(y_test, lstm_test_preds)

    print(f"Test RMSE - PLS: {pls_test_rmse:.4f}, SVR: {svr_test_rmse:.4f}, LSTM: {lstm_test_rmse:.4f}")

    # 9. Save Results
    print(f"Saving results to {args.output}...")

    # Create a DataFrame for test results
    results_df = pd.DataFrame({
        'True Value': y_test,
        'PLS Prediction': pls_test_preds,
        'SVR Prediction': svr_test_preds,
        'LSTM Prediction': lstm_test_preds
    })

    # Add a summary row or a separate sheet for RMSE
    metrics_df = pd.DataFrame({
        'Model': ['PLS', 'SVR', 'LSTM'],
        'Test RMSE': [pls_test_rmse, svr_test_rmse, lstm_test_rmse],
        'Best Params': [f"n_comp={best_n_components}", str(best_svr_params), str(best_lstm_params)]
    })

    # Write to Excel
    with pd.ExcelWriter(args.output, engine='openpyxl') as writer:
        results_df.to_excel(writer, sheet_name='Test Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Model Metrics', index=False)

    print("Pipeline completed successfully.")

if __name__ == '__main__':
    main()
