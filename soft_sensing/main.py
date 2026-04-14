import argparse
import pandas as pd
import numpy as np
from soft_sensing.data_processor import align_data, feature_selection
from soft_sensing.models import train_evaluate_svr, train_evaluate_pls, train_evaluate_lstm

def main():
    parser = argparse.ArgumentParser(description="Soft sensing pipeline")
    parser.add_argument("lab_data", help="Path to laboratory data .xlsx")
    parser.add_argument("rt_data", help="Path to real-time data .xlsx")
    parser.add_argument("-o", "--output", help="Output file path", default="results.xlsx")
    parser.add_argument("-t", "--target", help="Target column", required=True)
    args = parser.parse_args()

    print(f"Aligning data from {args.lab_data} and {args.rt_data}...")
    try:
        merged_df, time_col_lab, time_col_rt = align_data(args.lab_data, args.rt_data, args.target)
    except Exception as e:
        print(f"Data alignment failed: {e}")
        return

    print("Splitting data into 70% train, 15% validation, 15% test...")
    n = len(merged_df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = merged_df.iloc[:train_end]
    val_df = merged_df.iloc[train_end:val_end]
    test_df = merged_df.iloc[val_end:]

    print("Performing feature selection on training set...")
    try:
        selected_features = feature_selection(train_df, args.target, time_col_lab, time_col_rt)
    except Exception as e:
        print(f"Feature selection failed: {e}")
        return

    if not selected_features:
        print("No features selected (all correlations <= 0.1). Exiting.")
        return

    print(f"Selected features: {selected_features}")

    X_train = train_df[selected_features].values
    y_train = train_df[args.target].values
    X_val = val_df[selected_features].values
    y_val = val_df[args.target].values
    X_test = test_df[selected_features].values
    y_test = test_df[args.target].values

    print("Training and evaluating SVR...")
    svr_preds, svr_rmse = train_evaluate_svr(X_train, y_train, X_val, y_val, X_test, y_test)
    print(f"SVR Test RMSE: {svr_rmse:.4f}")

    print("Training and evaluating PLS...")
    pls_preds, pls_rmse = train_evaluate_pls(X_train, y_train, X_val, y_val, X_test, y_test)
    print(f"PLS Test RMSE: {pls_rmse:.4f}")

    print("Training and evaluating LSTM...")
    lstm_preds, lstm_rmse = train_evaluate_lstm(X_train, y_train, X_val, y_val, X_test, y_test)
    print(f"LSTM Test RMSE: {lstm_rmse:.4f}")

    # Create output dataframe for test set
    results_df = test_df.copy()
    results_df['SVR_Prediction'] = svr_preds
    results_df['PLS_Prediction'] = pls_preds
    results_df['LSTM_Prediction'] = lstm_preds

    # Save to excel
    print(f"Saving test set predictions to {args.output}...")
    # Add metrics summary as a separate sheet
    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output) as writer:
        results_df.to_excel(writer, sheet_name='Test_Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print("Pipeline completed successfully.")

if __name__ == "__main__":
    main()
