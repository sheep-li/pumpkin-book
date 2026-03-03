import argparse
import sys
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from align_data import align_datasets
from modeling import select_features, split_data_sequential

def main():
    parser = argparse.ArgumentParser(description="End-to-End Soft Sensing Pipeline")
    parser.add_argument("lab_data", help="Path to lab data excel file")
    parser.add_argument("rt_data", help="Path to real-time data excel file")
    parser.add_argument("target_col", help="Name of the target variable column in lab data")
    parser.add_argument("-o", "--output", default="results.xlsx", help="Output file path for predictions")

    args = parser.parse_args()

    # 1. Alignment
    print("--- Step 1: Data Alignment ---")
    aligned_df = align_datasets(args.lab_data, args.rt_data)

    # 2. Feature Selection
    print("\n--- Step 2: Feature Selection ---")
    if args.target_col not in aligned_df.columns:
        print(f"Error: Target column '{args.target_col}' not found in aligned data.", file=sys.stderr)
        sys.exit(1)

    # Drop rows with NaN in target
    aligned_df = aligned_df.dropna(subset=[args.target_col])

    selected_features = select_features(aligned_df, args.target_col, threshold=0.1)
    if not selected_features:
        print("No features selected based on correlation threshold. Exiting.", file=sys.stderr)
        sys.exit(1)

    X_df = aligned_df[selected_features]
    y_s = aligned_df[args.target_col]

    # Fill any NaNs in X
    X_df = X_df.ffill().bfill()

    # 3. Data Splitting
    print("\n--- Step 3: Data Splitting ---")
    X = X_df.values
    y = y_s.values

    X_train, y_train, X_val, y_val, X_test, y_test = split_data_sequential(X, y)
    print(f"Train size: {len(X_train)}, Val size: {len(X_val)}, Test size: {len(X_test)}")

    # 4. Scaling
    print("\n--- Step 4: Data Scaling ---")
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train_scaled = scaler_X.fit_transform(X_train)
    X_val_scaled = scaler_X.transform(X_val)
    X_test_scaled = scaler_X.transform(X_test)

    # Only scale y for models that need it, or we can scale and inverse_transform
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
    y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1)).flatten()
    y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).flatten()

    # Import modeling functions here to avoid circular imports if any
    from modeling import optimize_svr, optimize_pls, optimize_lstm, evaluate_lstm
    from sklearn.metrics import mean_squared_error

    # 5. Modeling and Evaluation
    print("\n--- Step 5: Modeling and Evaluation ---")
    results = {}

    # SVR
    svr_model = optimize_svr(X_train_scaled, y_train_scaled, X_val_scaled, y_val_scaled)
    y_pred_svr_scaled = svr_model.predict(X_test_scaled)
    y_pred_svr = scaler_y.inverse_transform(y_pred_svr_scaled.reshape(-1, 1)).flatten()
    rmse_svr = np.sqrt(mean_squared_error(y_test, y_pred_svr))
    print(f"SVR Test RMSE: {rmse_svr:.4f}")
    results['SVR'] = {'preds': y_pred_svr, 'rmse': rmse_svr}

    # PLS
    pls_model = optimize_pls(X_train_scaled, y_train_scaled, X_val_scaled, y_val_scaled)
    y_pred_pls_scaled = pls_model.predict(X_test_scaled).flatten()
    y_pred_pls = scaler_y.inverse_transform(y_pred_pls_scaled.reshape(-1, 1)).flatten()
    rmse_pls = np.sqrt(mean_squared_error(y_test, y_pred_pls))
    print(f"PLS Test RMSE: {rmse_pls:.4f}")
    results['PLS'] = {'preds': y_pred_pls, 'rmse': rmse_pls}

    # LSTM
    lstm_model, seq_len = optimize_lstm(X_train_scaled, y_train_scaled, X_val_scaled, y_val_scaled)
    if lstm_model is not None:
        y_pred_lstm_scaled, y_test_lstm_scaled = evaluate_lstm(lstm_model, X_test_scaled, y_test_scaled, seq_len)
        if len(y_pred_lstm_scaled) > 0:
            y_pred_lstm = scaler_y.inverse_transform(y_pred_lstm_scaled.reshape(-1, 1)).flatten()
            y_test_lstm = scaler_y.inverse_transform(y_test_lstm_scaled.reshape(-1, 1)).flatten()
            rmse_lstm = np.sqrt(mean_squared_error(y_test_lstm, y_pred_lstm))
            print(f"LSTM Test RMSE: {rmse_lstm:.4f}")
            results['LSTM'] = {'preds': y_pred_lstm, 'rmse': rmse_lstm, 'y_test_lstm': y_test_lstm}

            # Align predictions length since LSTM loses 'seq_len' first samples
            lstm_preds_full = np.full(len(y_test), np.nan)
            lstm_preds_full[seq_len:] = y_pred_lstm
            results['LSTM']['preds_full'] = lstm_preds_full
        else:
            print("LSTM Test set too small for evaluation.")
            results['LSTM'] = {'preds_full': np.full(len(y_test), np.nan), 'rmse': np.nan}
    else:
        results['LSTM'] = {'preds_full': np.full(len(y_test), np.nan), 'rmse': np.nan}

    # 6. Output to Excel
    print("\n--- Step 6: Saving Results ---")
    out_df = pd.DataFrame({
        'Actual_Test_Value': y_test,
        'SVR_Prediction': results['SVR']['preds'],
        'PLS_Prediction': results['PLS']['preds'],
        'LSTM_Prediction': results['LSTM']['preds_full']
    })

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [results['SVR']['rmse'], results['PLS']['rmse'], results['LSTM']['rmse']]
    })

    with pd.ExcelWriter(args.output, engine='openpyxl') as writer:
        out_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Results successfully saved to {args.output}")

if __name__ == "__main__":
    main()
