import argparse
import pandas as pd
from sklearn.metrics import root_mean_squared_error
from data_processing import align_data, split_data, select_features, detect_time_column
from models import optimize_svr, optimize_pls, optimize_lstm, predict_lstm

def main():
    parser = argparse.ArgumentParser(description="Soft sensing pipeline")
    parser.add_argument('lab_data_file', type=str, help='Path to laboratory data Excel file')
    parser.add_argument('rt_data_file', type=str, help='Path to real-time data Excel file')
    parser.add_argument('target_col', nargs='?', default=None, type=str, help='Target column name')
    parser.add_argument('-o', '--output_file', required=True, type=str, help='Output Excel file path')

    args = parser.parse_args()

    print("Loading data...")
    lab_df = pd.read_excel(args.lab_data_file)
    rt_df = pd.read_excel(args.rt_data_file)

    if args.target_col is None:
        # If target col is not provided, try to infer it from lab_df (assume it's the non-time column)
        time_col = detect_time_column(lab_df)
        potential_targets = [col for col in lab_df.columns if col != time_col]
        if len(potential_targets) >= 1:
            args.target_col = potential_targets[0]
            print(f"Target column not specified. Inferred: '{args.target_col}'")
        else:
            raise ValueError("Target column could not be inferred. Please specify it.")

    print("Aligning data...")
    aligned_df = align_data(lab_df, rt_df)

    # Remove rows where target is NaN
    aligned_df = aligned_df.dropna(subset=[args.target_col])

    print("Splitting data...")
    train_df, val_df, test_df = split_data(aligned_df)

    print("Selecting features...")
    selected_features = select_features(train_df, args.target_col)
    print(f"Selected {len(selected_features)} features: {selected_features}")

    if len(selected_features) == 0:
        raise ValueError("No features selected (all correlations <= 0.1). Check data.")

    X_train = train_df[selected_features]
    y_train = train_df[args.target_col]
    X_val = val_df[selected_features]
    y_val = val_df[args.target_col]
    X_test = test_df[selected_features]
    y_test = test_df[args.target_col]

    print("Optimizing SVR...")
    svr_model = optimize_svr(X_train, y_train, X_val, y_val)
    print("Optimizing PLS...")
    pls_model = optimize_pls(X_train, y_train, X_val, y_val)
    print("Optimizing LSTM...")
    lstm_info = optimize_lstm(X_train, y_train, X_val, y_val)

    print("Generating test predictions...")
    svr_preds = svr_model.predict(X_test)
    pls_preds = pls_model.predict(X_test).flatten()
    lstm_preds = predict_lstm(lstm_info, X_train, X_val, X_test)

    # Calculate RMSE metrics
    metrics = {
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [
            root_mean_squared_error(y_test, svr_preds),
            root_mean_squared_error(y_test, pls_preds),
            root_mean_squared_error(y_test, lstm_preds)
        ]
    }
    metrics_df = pd.DataFrame(metrics)
    print("\nMetrics:")
    print(metrics_df)

    # Create predictions DataFrame
    preds_df = pd.DataFrame({
        'Actual': y_test.values,
        'SVR_Prediction': svr_preds,
        'PLS_Prediction': pls_preds,
        'LSTM_Prediction': lstm_preds
    })

    time_col = detect_time_column(test_df)
    preds_df.insert(0, time_col, test_df[time_col].values)

    print(f"Saving output to {args.output_file}...")
    with pd.ExcelWriter(args.output_file) as writer:
        aligned_df.to_excel(writer, sheet_name='Aligned_Data', index=False)
        preds_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print("Done!")

if __name__ == "__main__":
    main()
