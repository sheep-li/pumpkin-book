import argparse
import pandas as pd
import numpy as np

from soft_sensing.data_processor import align_data, split_data, feature_selection
from soft_sensing.models import train_svr, train_pls, train_lstm

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Data Alignment and Modeling Pipeline")
    parser.add_argument("lab_data_file", help="Path to laboratory data Excel file")
    parser.add_argument("rt_data_file", help="Path to real-time data Excel file")
    parser.add_argument("-o", "--output", dest="output_file", default="results.xlsx", help="Path to output results Excel file")
    parser.add_argument("-t", "--target", dest="target_col", default="target", help="Name of the target column in laboratory data")

    args = parser.parse_args()

    print(f"Loading data from {args.lab_data_file} and {args.rt_data_file}...")
    lab_df = pd.read_excel(args.lab_data_file)
    rt_df = pd.read_excel(args.rt_data_file)

    print("Aligning data...")
    aligned_df, time_col = align_data(lab_df, rt_df)

    # Ensure target column exists
    if args.target_col not in aligned_df.columns:
        # Default to the first numeric column from lab_df if target is not found
        numeric_cols = lab_df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            args.target_col = numeric_cols[0]
            print(f"Target column '{args.target_col}' not found. Using '{args.target_col}' instead.")
        else:
            raise ValueError(f"Target column '{args.target_col}' not found in aligned data.")

    print("Splitting data...")
    train_df, val_df, test_df = split_data(aligned_df)

    print("Selecting features...")
    train_df, val_df, test_df = feature_selection(train_df, val_df, test_df, args.target_col)

    # Prepare features and target
    X_train = train_df.drop(columns=[args.target_col]).values
    y_train = train_df[args.target_col].values

    X_val = val_df.drop(columns=[args.target_col]).values
    y_val = val_df[args.target_col].values

    X_test = test_df.drop(columns=[args.target_col]).values
    y_test = test_df[args.target_col].values

    print(f"Data shapes - Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    print("Training SVR...")
    svr_preds, svr_rmse, _ = train_svr(X_train, y_train, X_val, y_val, X_test, y_test)
    print(f"SVR Test RMSE: {svr_rmse:.4f}")

    print("Training PLS...")
    pls_preds, pls_rmse, _ = train_pls(X_train, y_train, X_val, y_val, X_test, y_test)
    print(f"PLS Test RMSE: {pls_rmse:.4f}")

    print("Training PyTorch LSTM...")
    lstm_preds, lstm_rmse, _ = train_lstm(X_train, y_train, X_val, y_val, X_test, y_test)
    print(f"LSTM Test RMSE: {lstm_rmse:.4f}")

    print(f"Saving results to {args.output_file}...")
    results_df = test_df.copy()

    # Re-insert the time column if it's available
    test_start_idx = len(train_df) + len(val_df)
    if time_col in aligned_df.columns:
        results_df[time_col] = aligned_df.iloc[test_start_idx:][time_col].values

    results_df['SVR_Prediction'] = svr_preds
    results_df['PLS_Prediction'] = pls_preds
    results_df['LSTM_Prediction'] = lstm_preds

    # Create a summary dataframe for metrics
    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output_file) as writer:
        results_df.to_excel(writer, sheet_name='Test_Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print("Done!")

if __name__ == "__main__":
    main()