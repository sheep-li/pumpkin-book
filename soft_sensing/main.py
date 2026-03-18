import argparse

import pandas as pd
import numpy as np
from sklearn.metrics import root_mean_squared_error

from data_processing import load_and_align_data, feature_selection_and_split
from models import train_svr, train_pls, train_lstm

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing ML Pipeline")
    parser.add_argument("lab_data_file", help="Path to the laboratory data .xlsx file")
    parser.add_argument("rt_data_file", help="Path to the real-time data .xlsx file")
    parser.add_argument("target_col", help="The name of the target column to predict")
    parser.add_argument("-o", "--output_file", required=True, help="Path for the output test results .xlsx file")
    args = parser.parse_args()

    print(f"Loading and aligning data from {args.lab_data_file} and {args.rt_data_file}...")

    try:
        aligned_data = load_and_align_data(args.lab_data_file, args.rt_data_file)
    except Exception as e:
        print(f"Error loading and aligning data: {e}")
        return

    print("Selecting features and splitting data...")
    try:
        train_set, val_set, test_set, features = feature_selection_and_split(aligned_data, args.target_col)
    except Exception as e:
        print(f"Error during feature selection and splitting: {e}")
        return

    X_train, y_train = train_set
    X_val, y_val = val_set
    X_test, y_test = test_set

    results = {"True_Value": y_test}

    print("Training SVR...")
    svr_model = train_svr(X_train, y_train, X_val, y_val)
    svr_preds = svr_model.predict(X_test)
    svr_rmse = root_mean_squared_error(y_test, svr_preds)
    print(f"SVR RMSE on Test Set: {svr_rmse:.4f}")
    results["SVR_Pred"] = svr_preds

    print("Training PLS...")
    pls_model = train_pls(X_train, y_train, X_val, y_val)
    pls_preds = pls_model.predict(X_test).flatten()
    pls_rmse = root_mean_squared_error(y_test, pls_preds)
    print(f"PLS RMSE on Test Set: {pls_rmse:.4f}")
    results["PLS_Pred"] = pls_preds

    print("Training LSTM...")
    seq_length = 5
    if len(X_train) <= seq_length or len(X_val) <= seq_length or len(X_test) <= seq_length:
        print("Data is too small for LSTM sequence length of 5. Skipping LSTM.")
    else:
        lstm_preds, lstm_true = train_lstm(X_train, y_train, X_val, y_val, X_test, y_test, seq_length=seq_length)
        lstm_rmse = root_mean_squared_error(lstm_true, lstm_preds)
        print(f"LSTM RMSE on Test Set: {lstm_rmse:.4f}")

        # Pad LSTM predictions to align with the rest of the test set since it consumed seq_length elements
        padded_lstm_preds = np.full(len(y_test), np.nan)
        padded_lstm_preds[seq_length:] = lstm_preds
        results["LSTM_Pred"] = padded_lstm_preds

    # Save to Excel
    print(f"Saving test results to {args.output_file}...")
    df_results = pd.DataFrame(results)

    # Add a row for RMSE at the end or as a separate summary sheet
    # We will write to a single sheet for simplicity
    with pd.ExcelWriter(args.output_file) as writer:
        df_results.to_excel(writer, index=False, sheet_name="Test Predictions")

        # Write RMSE summary
        summary_data = {
            "Model": ["SVR", "PLS"],
            "RMSE": [svr_rmse, pls_rmse]
        }
        if "LSTM_Pred" in results:
            summary_data["Model"].append("LSTM")
            summary_data["RMSE"].append(lstm_rmse)

        df_summary = pd.DataFrame(summary_data)
        df_summary.to_excel(writer, index=False, sheet_name="Metrics Summary")

    print("Pipeline completed successfully!")

if __name__ == "__main__":
    main()
