import argparse
import pandas as pd
import numpy as np

import torch
from sklearn.metrics import root_mean_squared_error
from soft_sensing.data_processor import align_data
from soft_sensing.feature_selector import select_features
from soft_sensing.models import sequential_split, optimize_svr, optimize_pls
from soft_sensing.lstm import optimize_lstm, create_sliding_windows

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Data Pipeline")
    parser.add_argument("lab_data", help="Path to laboratory data Excel file")
    parser.add_argument("rt_data", help="Path to real-time data Excel file")
    parser.add_argument("-o", "--output", required=True, help="Path to output Excel file")

    args = parser.parse_args()

    print(f"Reading data...")
    lab_df = pd.read_excel(args.lab_data)
    rt_df = pd.read_excel(args.rt_data)

    print(f"Aligning data...")
    merged_df, time_col = align_data(lab_df, rt_df)

    # Identify target column. We'll assume the target column is the first numeric
    # column from the laboratory data that is not the time column.
    # To find it, let's look at the columns from lab_df.
    target_col = None
    for col in lab_df.columns:
        if col != time_col and pd.api.types.is_numeric_dtype(lab_df[col]):
            target_col = col
            break

    if not target_col:
        raise ValueError("Could not automatically determine numeric target column from lab data.")

    print(f"Target column detected as: {target_col}")

    # Clean data: drop rows where target is missing
    merged_df = merged_df.dropna(subset=[target_col])

    # Fill missing values for features using ffill then bfill
    feature_cols = [c for c in merged_df.columns if c not in [time_col, target_col]]
    merged_df[feature_cols] = merged_df[feature_cols].ffill().bfill()

    # Split data sequentially
    print(f"Splitting data sequentially (70% train, 15% val, 15% test)...")
    train_df, val_df, test_df = sequential_split(merged_df)

    # Feature Selection on training data
    print(f"Selecting features...")
    selected_features = select_features(train_df, target_col, threshold=0.1)
    print(f"Selected {len(selected_features)} features.")

    if len(selected_features) == 0:
        raise ValueError("No features selected with correlation > 0.1")

    # Prepare matrices
    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    # Optimize models
    print("Optimizing SVR...")
    svr_model, svr_val_rmse = optimize_svr(X_train, y_train, X_val, y_val)
    print(f"Best SVR Val RMSE: {svr_val_rmse:.4f}")

    print("Optimizing PLS...")
    pls_model, pls_val_rmse = optimize_pls(X_train, y_train, X_val, y_val)
    print(f"Best PLS Val RMSE: {pls_val_rmse:.4f}")

    print("Optimizing LSTM...")
    lstm_model, lstm_scaler, lstm_seq_length, lstm_val_rmse = optimize_lstm(X_train, y_train, X_val, y_val)
    print(f"Best LSTM Val RMSE: {lstm_val_rmse:.4f}")

    # Test Evaluation
    print("\n--- Test Set Evaluation ---")
    results = {"Model": [], "Test RMSE": []}

    test_results_df = test_df[[time_col, target_col]].copy()
    test_results_df.rename(columns={target_col: "Actual"}, inplace=True)

    # SVR Test
    svr_preds = svr_model.predict(X_test)
    svr_test_rmse = root_mean_squared_error(y_test, svr_preds)
    results["Model"].append("SVR")
    results["Test RMSE"].append(svr_test_rmse)
    test_results_df["SVR_Prediction"] = svr_preds

    # PLS Test
    pls_preds = pls_model.predict(X_test).flatten()
    pls_test_rmse = root_mean_squared_error(y_test, pls_preds)
    results["Model"].append("PLS")
    results["Test RMSE"].append(pls_test_rmse)
    test_results_df["PLS_Prediction"] = pls_preds

    # LSTM Test
    if lstm_model is not None:
        X_test_scaled = lstm_scaler.transform(X_test)
        X_test_win, y_test_win = create_sliding_windows(X_test_scaled, y_test, lstm_seq_length)
        if len(X_test_win) > 0:
            lstm_model.eval()
            with torch.no_grad():
                X_test_tensor = torch.tensor(X_test_win, dtype=torch.float32)
                lstm_preds = lstm_model(X_test_tensor).numpy().flatten()
                lstm_test_rmse = root_mean_squared_error(y_test_win, lstm_preds)
                results["Model"].append("LSTM")
                results["Test RMSE"].append(lstm_test_rmse)

                # Pad predictions at the beginning to match test_df length
                pad = [np.nan] * lstm_seq_length
                test_results_df["LSTM_Prediction"] = pad + list(lstm_preds)
        else:
            print("Warning: Test set too small for LSTM sliding window.")

    # Print metrics
    metrics_df = pd.DataFrame(results)
    print(metrics_df)

    # Save results to Excel
    print(f"Saving results to {args.output}...")
    with pd.ExcelWriter(args.output) as writer:
        test_results_df.to_excel(writer, sheet_name="Predictions", index=False)
        metrics_df.to_excel(writer, sheet_name="Metrics", index=False)
        merged_df.to_excel(writer, sheet_name="Aligned_Data", index=False)

    print("Done.")

if __name__ == "__main__":
    main()
