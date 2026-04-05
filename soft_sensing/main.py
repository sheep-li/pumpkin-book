import argparse
import pandas as pd
import numpy as np
import os
from sklearn.metrics import root_mean_squared_error
from soft_sensing.data_processor import process_and_align_data
from soft_sensing.models import select_features, train_svr, train_pls, predict_pls, train_lstm

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Pipeline")
    parser.add_argument("lab_data", help="Path to the laboratory data Excel file")
    parser.add_argument("rt_data", help="Path to the real-time data Excel file")
    parser.add_argument("-o", "--output", required=True, help="Path to save the output test set predictions Excel file")

    args = parser.parse_args()

    print("Aligning data...")
    merged_df, time_col = process_and_align_data(args.lab_data, args.rt_data)

    if merged_df.empty:
        raise ValueError("Merged dataframe is empty. Check timestamps and data alignment.")

    print(f"Data aligned. Shape: {merged_df.shape}")

    # We assume the target column is the one from the lab data that is NOT the time column
    # If there are multiple, we'll just pick the first numeric one for demonstration,
    # or the user can specify. For now, let's pick the last column of lab_df before merge,
    # but since it's merged, let's identify the lab columns.
    lab_cols = pd.read_excel(args.lab_data).columns.tolist()
    lab_cols.remove(time_col)

    if not lab_cols:
        raise ValueError("No target column found in lab data.")

    # We assume the first column in lab_data (excluding time) is the target
    target_col = lab_cols[0]

    print(f"Assuming target column: {target_col}")

    # Drop rows with NaN in target
    merged_df = merged_df.dropna(subset=[target_col])

    # Forward fill then backward fill other columns
    # We use ffill and bfill directly
    merged_df = merged_df.ffill().bfill()

    # Sequential Split: 70% Train, 15% Val, 15% Test
    n = len(merged_df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = merged_df.iloc[:train_end]
    val_df = merged_df.iloc[train_end:val_end]
    test_df = merged_df.iloc[val_end:]

    print(f"Split sizes -> Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    if len(train_df) == 0 or len(val_df) == 0 or len(test_df) == 0:
         raise ValueError("Dataset is too small to perform a 70/15/15 split.")

    print("Selecting features...")
    selected_features = select_features(train_df, target_col, threshold=0.1)

    if not selected_features:
        raise ValueError("No features selected. Correlation threshold might be too high.")

    print(f"Selected {len(selected_features)} features.")

    X_train = train_df[selected_features]
    y_train = train_df[target_col]
    X_val = val_df[selected_features]
    y_val = val_df[target_col]
    X_test = test_df[selected_features]
    y_test = test_df[target_col]

    print("Training SVR...")
    svr_model = train_svr(X_train, y_train, X_val, y_val)

    print("Training PLS...")
    pls_model = train_pls(X_train, y_train, X_val, y_val)

    print("Training LSTM...")
    lstm_model = train_lstm(X_train, y_train, X_val, y_val)

    print("Evaluating models on Test set...")
    svr_preds = svr_model.predict(X_test)
    pls_preds = predict_pls(pls_model, X_test)
    lstm_preds = lstm_model.predict(X_test)

    svr_rmse = root_mean_squared_error(y_test, svr_preds)
    pls_rmse = root_mean_squared_error(y_test, pls_preds)
    lstm_rmse = root_mean_squared_error(y_test, lstm_preds)

    print(f"Test RMSE -> SVR: {svr_rmse:.4f}, PLS: {pls_rmse:.4f}, LSTM: {lstm_rmse:.4f}")

    # Save test set predictions to Excel
    out_df = test_df[[time_col, target_col]].copy()
    out_df.rename(columns={target_col: 'Actual'}, inplace=True)
    out_df['SVR_Prediction'] = svr_preds
    out_df['PLS_Prediction'] = pls_preds
    out_df['LSTM_Prediction'] = lstm_preds

    out_df.to_excel(args.output, index=False)
    print(f"Saved test set predictions to {args.output}")

if __name__ == "__main__":
    main()
