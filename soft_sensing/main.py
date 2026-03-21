import argparse
import pandas as pd
from sklearn.metrics import root_mean_squared_error

from soft_sensing.data_processing import load_and_align_data, select_features, split_data, detect_time_column
from soft_sensing.models import train_svr, train_pls, train_lstm, predict_lstm

def main():
    parser = argparse.ArgumentParser(description="Soft sensing pipeline.")
    parser.add_argument('lab_data_file', help="Path to laboratory data Excel file")
    parser.add_argument('rt_data_file', help="Path to real-time data Excel file")
    parser.add_argument('target_col', nargs='?', default=None, help="Name of target column. If not provided, assumed to be the first non-time column in lab_data_file.")
    parser.add_argument('-o', '--output', dest='output_file', required=True, help="Path to output predictions Excel file")

    args = parser.parse_args()

    print(f"Loading and aligning data from {args.lab_data_file} and {args.rt_data_file}...")
    merged_data = load_and_align_data(args.lab_data_file, args.rt_data_file)

    # Determine target column
    target_col = args.target_col
    if not target_col:
        lab_time_col = detect_time_column(pd.read_excel(args.lab_data_file))
        lab_cols = pd.read_excel(args.lab_data_file).columns
        non_time_cols = [c for c in lab_cols if c != lab_time_col]
        if not non_time_cols:
            raise ValueError("No target column found in laboratory data.")
        target_col = non_time_cols[0]

    print(f"Target column: {target_col}")

    # Drop rows where target is NaN (since merge_asof might align NaNs or target itself could have NaNs)
    merged_data = merged_data.dropna(subset=[target_col])

    print("Selecting features...")
    features = select_features(merged_data, target_col)
    if not features:
        raise ValueError("No features selected (all correlations below threshold).")

    print(f"Selected features: {features}")

    # Drop rows with NaN in features
    merged_data = merged_data.dropna(subset=features)

    print("Splitting data...")
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(merged_data, target_col, features)

    results_df = pd.DataFrame()
    results_df['Actual'] = y_test.values

    # SVR
    print("Training SVR...")
    svr_model, svr_val_rmse = train_svr(X_train, y_train, X_val, y_val)
    svr_preds = svr_model.predict(X_test)
    svr_test_rmse = root_mean_squared_error(y_test, svr_preds)
    results_df['SVR_Pred'] = svr_preds
    print(f"SVR Validation RMSE: {svr_val_rmse:.4f}, Test RMSE: {svr_test_rmse:.4f}")

    # PLS
    print("Training PLS...")
    pls_model, pls_val_rmse = train_pls(X_train, y_train, X_val, y_val)
    pls_preds = pls_model.predict(X_test).flatten()
    pls_test_rmse = root_mean_squared_error(y_test, pls_preds)
    results_df['PLS_Pred'] = pls_preds
    print(f"PLS Validation RMSE: {pls_val_rmse:.4f}, Test RMSE: {pls_test_rmse:.4f}")

    # LSTM
    print("Training LSTM...")
    lstm_model, lstm_val_rmse, lstm_scaler = train_lstm(X_train, y_train, X_val, y_val)
    lstm_preds = predict_lstm(lstm_model, lstm_scaler, X_test)
    lstm_test_rmse = root_mean_squared_error(y_test, lstm_preds)
    results_df['LSTM_Pred'] = lstm_preds
    print(f"LSTM Validation RMSE: {lstm_val_rmse:.4f}, Test RMSE: {lstm_test_rmse:.4f}")

    # Save results
    print(f"Saving predictions to {args.output_file}...")

    # We can also save the metrics in a second sheet
    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Val_RMSE': [svr_val_rmse, pls_val_rmse, lstm_val_rmse],
        'Test_RMSE': [svr_test_rmse, pls_test_rmse, lstm_test_rmse]
    })

    with pd.ExcelWriter(args.output_file) as writer:
        results_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print("Pipeline completed successfully.")

if __name__ == "__main__":
    main()
