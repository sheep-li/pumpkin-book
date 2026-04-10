import argparse
import pandas as pd
import numpy as np
from soft_sensing.data_processor import align_data, split_data, detect_time_col
from soft_sensing.feature_selector import select_features
from soft_sensing.models import train_evaluate_svr, train_evaluate_pls, train_evaluate_lstm

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Data Pipeline")
    parser.add_argument("lab_data", help="Path to laboratory excel file")
    parser.add_argument("rt_data", help="Path to real-time excel file")
    parser.add_argument("-o", "--output", default="output.xlsx", help="Output predictions excel file")
    parser.add_argument("-t", "--target", default="target", help="Name of target column in lab data")

    args = parser.parse_args()

    print("Loading data...")
    lab_df = pd.read_excel(args.lab_data)
    rt_df = pd.read_excel(args.rt_data)

    print("Aligning data...")
    merged_df = align_data(lab_df, rt_df)

    # Identify target col
    if args.target not in merged_df.columns:
        print(f"Warning: Target column '{args.target}' not found. Using the last numeric column as target.")
        numeric_cols = merged_df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            target_col = numeric_cols[-1]
        else:
            raise ValueError("No numeric columns found for target.")
    else:
        target_col = args.target

    print(f"Using target column: {target_col}")

    print("Splitting data...")
    train_df, val_df, test_df = split_data(merged_df)

    print("Selecting features...")
    features = select_features(train_df, target_col)
    print(f"Selected {len(features)} features: {features}")
    if len(features) == 0:
         raise ValueError("No features selected. Try lowering threshold or check data.")

    X_train, y_train = train_df[features], train_df[target_col]
    X_val, y_val = val_df[features], val_df[target_col]
    X_test, y_test = test_df[features], test_df[target_col]

    print("Training SVR...")
    svr_model, svr_preds, svr_rmse, svr_val_rmse = train_evaluate_svr(X_train, y_train, X_val, y_val, X_test, y_test)
    print(f"SVR Test RMSE: {svr_rmse:.4f}")

    print("Training PLS...")
    pls_model, pls_preds, pls_rmse, pls_val_rmse = train_evaluate_pls(X_train, y_train, X_val, y_val, X_test, y_test)
    print(f"PLS Test RMSE: {pls_rmse:.4f}")

    print("Training LSTM...")
    lstm_model, lstm_preds, lstm_rmse, lstm_val_rmse = train_evaluate_lstm(X_train, y_train, X_val, y_val, X_test, y_test)
    print(f"LSTM Test RMSE: {lstm_rmse:.4f}")

    print("Saving results...")
    # Prepare output dataframe
    output_df = test_df.copy()
    output_df['SVR_Predictions'] = svr_preds
    output_df['PLS_Predictions'] = pls_preds
    output_df['LSTM_Predictions'] = lstm_preds

    # Save metrics in a separate sheet or dataframe.
    # For simplicity, we just save output_df to excel, and print metrics.
    # We can use ExcelWriter to save both.
    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output) as writer:
        output_df.to_excel(writer, sheet_name='Test_Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Pipeline completed successfully. Results saved to {args.output}")

if __name__ == "__main__":
    main()
