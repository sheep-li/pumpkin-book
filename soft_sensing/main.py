import argparse
import pandas as pd
from sklearn.metrics import root_mean_squared_error
from soft_sensing.data_processor import align_data, split_data, feature_selection
from soft_sensing.models import train_svr, train_pls, train_lstm

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Pipeline")
    parser.add_argument("lab_data_file", help="Path to laboratory data Excel file")
    parser.add_argument("rt_data_file", help="Path to real-time data Excel file")
    parser.add_argument("-o", "--output_file", required=True, help="Path to output predictions Excel file")
    args = parser.parse_args()

    print(f"Loading lab data from {args.lab_data_file}...")
    lab_df = pd.read_excel(args.lab_data_file)
    print(f"Loading real-time data from {args.rt_data_file}...")
    rt_df = pd.read_excel(args.rt_data_file)

    # Define the target column (assuming it's the only non-time numeric column in lab data)
    # or prompt for it/configure it. For now, assume the first non-time numeric column
    print("Aligning data...")
    aligned_df, time_col = align_data(lab_df, rt_df)

    # We assume the target column is the first numeric column from lab_df that is not the time column
    lab_numeric_cols = lab_df.select_dtypes(include=['number']).columns
    target_cols = [c for c in lab_numeric_cols if c != time_col]
    if not target_cols:
        raise ValueError("Could not determine target column from laboratory data.")
    target_col = target_cols[0]
    print(f"Target column detected as: {target_col}")

    # Forward/backward fill missing values directly to avoid deprecation warnings
    aligned_df = aligned_df.ffill().bfill()

    # Drop rows where target is NaN (should be none after ffill/bfill, but just in case)
    aligned_df = aligned_df.dropna(subset=[target_col])

    print("Splitting data...")
    train_df, val_df, test_df = split_data(aligned_df)

    print("Performing feature selection...")
    selected_features = feature_selection(train_df, target_col, threshold=0.1)
    print(f"Selected {len(selected_features)} features.")

    if not selected_features:
        raise ValueError("No features selected. Decrease the correlation threshold.")

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    print("Training SVR...")
    svr_model = train_svr(X_train, y_train, X_val, y_val)
    svr_preds = svr_model.predict(X_test)
    svr_rmse = root_mean_squared_error(y_test, svr_preds)

    print("Training PLS...")
    pls_model = train_pls(X_train, y_train, X_val, y_val)
    # Ensure PLS predictions are flattened (train_pls handles flattening during validation, but we also need to flatten during test)
    pls_preds = pls_model.predict(X_test).flatten()
    pls_rmse = root_mean_squared_error(y_test, pls_preds)

    print("Training LSTM...")
    lstm_model = train_lstm(X_train, y_train, X_val, y_val)
    lstm_preds = lstm_model.predict(X_test)
    # Ensure lengths match
    min_len = min(len(y_test), len(lstm_preds))
    lstm_rmse = root_mean_squared_error(y_test[-min_len:], lstm_preds[-min_len:])

    # Pad lstm_preds if needed so we can put it in the dataframe
    if len(lstm_preds) < len(y_test):
        pad = np.full(len(y_test) - len(lstm_preds), np.nan)
        lstm_preds_full = np.concatenate([pad, lstm_preds])
    else:
        lstm_preds_full = lstm_preds[-len(y_test):]

    print(f"\nResults on Test Set:")
    print(f"SVR RMSE:  {svr_rmse:.4f}")
    print(f"PLS RMSE:  {pls_rmse:.4f}")
    print(f"LSTM RMSE: {lstm_rmse:.4f}")

    results_df = test_df[[time_col, target_col]].copy()
    results_df = results_df.rename(columns={target_col: 'Actual'})
    results_df['SVR_Prediction'] = svr_preds
    results_df['PLS_Prediction'] = pls_preds
    results_df['LSTM_Prediction'] = lstm_preds_full

    print(f"\nSaving results to {args.output_file}...")
    results_df.to_excel(args.output_file, index=False)
    print("Done!")

if __name__ == "__main__":
    main()
