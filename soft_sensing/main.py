import argparse
import pandas as pd
from align_data import align_data, detect_timestamp_col
from modeling import select_features, split_data, evaluate_pls, evaluate_svr, evaluate_lstm

def main():
    parser = argparse.ArgumentParser(description="End-to-end soft sensing pipeline.")
    parser.add_argument("lab_data_file", help="Path to the lab data Excel file.")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file.")
    parser.add_argument("target_col", help="Name of the target variable column in the lab data.")
    parser.add_argument("-o", "--output", help="Path to save the test results Excel file.", required=True)

    args = parser.parse_args()

    print("--- Step 1: Aligning Data ---")
    aligned_data = align_data(args.lab_data_file, args.rt_data_file)

    # We expect the target col to be present in the aligned data
    if args.target_col not in aligned_data.columns:
        raise ValueError(f"Target column '{args.target_col}' not found in the aligned data.")

    print("\n--- Step 2: Feature Selection ---")
    selected_features = select_features(aligned_data, args.target_col, threshold=0.1)

    if not selected_features:
        print("Warning: No features selected based on the threshold. Using all numeric features.")
        numeric_cols = aligned_data.select_dtypes(include=['number']).columns.tolist()
        if args.target_col in numeric_cols:
            numeric_cols.remove(args.target_col)
        selected_features = numeric_cols

    print("\n--- Step 3: Data Splitting ---")
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(
        aligned_data, args.target_col, selected_features
    )

    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError("Dataset is too small to split effectively.")

    print("\n--- Step 4: Modeling ---")

    print("\nEvaluating PLS:")
    pls_preds, pls_rmse = evaluate_pls(X_train, y_train, X_val, y_val, X_test, y_test)

    print("\nEvaluating SVR:")
    svr_preds, svr_rmse = evaluate_svr(X_train, y_train, X_val, y_val, X_test, y_test)

    print("\nEvaluating LSTM:")
    lstm_preds, lstm_rmse = evaluate_lstm(X_train, y_train, X_val, y_val, X_test, y_test)

    print("\n--- Step 5: Saving Results ---")
    results_df = pd.DataFrame({
        'Actual': y_test,
        'PLS_Pred': pls_preds,
        'SVR_Pred': svr_preds,
        'LSTM_Pred': lstm_preds
    })

    results_df.to_excel(args.output, index=False)
    print(f"Test results saved to {args.output}")

    print(f"\nFinal Test RMSE Summary:")
    print(f"PLS:  {pls_rmse:.4f}")
    print(f"SVR:  {svr_rmse:.4f}")
    print(f"LSTM: {lstm_rmse:.4f}")

if __name__ == "__main__":
    main()
