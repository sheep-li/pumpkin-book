import argparse
import pandas as pd
import numpy as np
import math
from sklearn.metrics import mean_squared_error
import torch

from align_data import align_data
from modeling import (
    feature_selection,
    sequential_train_val_test_split,
    build_svr_model,
    build_pls_model,
    build_lstm_model,
    create_sequences
)

def evaluate_and_save(aligned_df, target_col, selected_features, X_test, y_test, svr_model, svr_scaler, pls_model, pls_scaler, lstm_model, lstm_scaler_X, lstm_scaler_y, seq_length, output_file):
    print(f"Evaluating models on Test set (N={len(y_test)})...")

    # SVR Test
    X_test_scaled_svr = svr_scaler.transform(X_test)
    svr_test_preds = svr_model.predict(X_test_scaled_svr)
    svr_test_rmse = math.sqrt(mean_squared_error(y_test, svr_test_preds))
    print(f"SVR Test RMSE: {svr_test_rmse:.4f}")

    # PLS Test
    X_test_scaled_pls = pls_scaler.transform(X_test)
    pls_test_preds = pls_model.predict(X_test_scaled_pls).flatten()
    pls_test_rmse = math.sqrt(mean_squared_error(y_test, pls_test_preds))
    print(f"PLS Test RMSE: {pls_test_rmse:.4f}")

    # LSTM Test
    X_test_np = X_test.values
    y_test_np = y_test.values.reshape(-1, 1)

    X_test_scaled_lstm = lstm_scaler_X.transform(X_test_np)
    y_test_scaled_lstm = lstm_scaler_y.transform(y_test_np)

    X_test_seq, y_test_seq = create_sequences(X_test_scaled_lstm, y_test_scaled_lstm, seq_length)

    lstm_test_preds = np.full(len(y_test), np.nan)
    if lstm_model is not None and len(X_test_seq) > 0:
        X_test_t = torch.tensor(X_test_seq, dtype=torch.float32)
        lstm_model.eval()
        with torch.no_grad():
            preds_scaled = lstm_model(X_test_t).numpy()
            preds_orig = lstm_scaler_y.inverse_transform(preds_scaled).flatten()

            # Pad the predictions with NaNs for the initial sequence length that couldn't be predicted
            lstm_test_preds[seq_length:] = preds_orig

            # Calculate RMSE only on the parts we could predict
            valid_idx = ~np.isnan(lstm_test_preds)
            if np.sum(valid_idx) > 0:
                lstm_test_rmse = math.sqrt(mean_squared_error(y_test[valid_idx], lstm_test_preds[valid_idx]))
                print(f"LSTM Test RMSE: {lstm_test_rmse:.4f}")
            else:
                print("LSTM Test RMSE: N/A (Test set too small for sequence length)")
    else:
        print("LSTM Test RMSE: N/A (Model not trained or Test set too small)")

    # Prepare result dataframe
    # Make sure to use .loc to align correctly by original indices
    results_df = pd.DataFrame(index=y_test.index)
    results_df['Actual_' + target_col] = y_test
    results_df['SVR_Prediction'] = svr_test_preds
    results_df['PLS_Prediction'] = pls_test_preds
    results_df['LSTM_Prediction'] = lstm_test_preds

    # Include features
    for f in selected_features:
        results_df[f] = X_test[f]

    # Include timestamp if available in test set
    ts_cols = [c for c in aligned_df.columns if 'time' in c.lower() or 'date' in c.lower() or '时间' in c]
    for ts_col in ts_cols:
        results_df[ts_col] = aligned_df.loc[y_test.index, ts_col]

    # Reorder columns
    cols = ts_cols + ['Actual_' + target_col, 'SVR_Prediction', 'PLS_Prediction', 'LSTM_Prediction'] + selected_features
    # Ensure all exist
    cols = [c for c in cols if c in results_df.columns]
    results_df = results_df[cols]

    print(f"Saving test results to {output_file}...")
    results_df.to_excel(output_file, index=False)
    print("Done!")

    # Summary of RMSEs to print at the end
    print("\n--- Summary ---")
    print(f"SVR RMSE: {svr_test_rmse:.4f}")
    print(f"PLS RMSE: {pls_test_rmse:.4f}")
    if lstm_model is not None and len(X_test_seq) > 0 and np.sum(~np.isnan(lstm_test_preds)) > 0:
        print(f"LSTM RMSE: {lstm_test_rmse:.4f}")
    else:
        print("LSTM RMSE: N/A")

def main():
    parser = argparse.ArgumentParser(description="End-to-end soft sensing pipeline.")
    parser.add_argument("lab_data_file", help="Path to the lab data Excel file")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file")
    parser.add_argument("target_col", help="Target column to predict")
    parser.add_argument("-o", "--output", dest="output_file", help="Path to save the test results Excel file", required=True)

    args = parser.parse_args()

    # 1. Align Data
    print("\n[1/4] Aligning Data...")
    aligned_df = align_data(args.lab_data_file, args.rt_data_file)

    # Drop rows where target is NaN
    before_drop = len(aligned_df)
    aligned_df = aligned_df.dropna(subset=[args.target_col])
    after_drop = len(aligned_df)
    if before_drop != after_drop:
        print(f"Dropped {before_drop - after_drop} rows with missing target values.")

    # Drop rows with any NaN in features for simplicity
    before_drop = len(aligned_df)
    aligned_df = aligned_df.dropna()
    after_drop = len(aligned_df)
    if before_drop != after_drop:
        print(f"Dropped {before_drop - after_drop} rows with missing feature values.")

    if len(aligned_df) == 0:
        raise ValueError("No valid data left after dropping NaNs. Check your input files.")

    # 2. Feature Selection
    print("\n[2/4] Selecting Features...")
    selected_features = feature_selection(aligned_df, args.target_col, threshold=0.01) # Low threshold just to make sure we select something
    if not selected_features:
        raise ValueError("No features selected. Try lowering the correlation threshold or check your data.")

    # 3. Data Splitting
    print("\n[3/4] Splitting Data...")
    X_train, y_train, X_val, y_val, X_test, y_test = sequential_train_val_test_split(aligned_df, selected_features, args.target_col)

    # 4. Modeling & Hyperparameter Optimization
    print("\n[4/4] Training Models...")

    svr_model, svr_scaler = build_svr_model(X_train, y_train, X_val, y_val)
    pls_model, pls_scaler = build_pls_model(X_train, y_train, X_val, y_val)

    # Adjust seq_length if dataset is too small
    seq_length = 5
    if len(X_train) <= seq_length * 2:
        seq_length = max(1, len(X_train) // 4)
        print(f"Dataset is small, adjusted LSTM seq_length to {seq_length}")

    lstm_model, lstm_scaler_X, lstm_scaler_y, seq_length = build_lstm_model(X_train, y_train, X_val, y_val, seq_length=seq_length)

    # 5. Evaluate and Save Results
    evaluate_and_save(
        aligned_df,
        args.target_col,
        selected_features,
        X_test,
        y_test,
        svr_model,
        svr_scaler,
        pls_model,
        pls_scaler,
        lstm_model,
        lstm_scaler_X,
        lstm_scaler_y,
        seq_length,
        args.output_file
    )

if __name__ == "__main__":
    main()
