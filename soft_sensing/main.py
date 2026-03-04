import argparse
import pandas as pd
from sklearn.preprocessing import StandardScaler
from align_data import align_data, find_timestamp_column
from modeling import (
    select_features,
    split_data,
    optimize_svr,
    optimize_pls,
    optimize_lstm,
    evaluate_model
)

def main():
    parser = argparse.ArgumentParser(description="End-to-end soft sensing pipeline.")
    parser.add_argument("lab_data_file", help="Path to the low-frequency lab data Excel file.")
    parser.add_argument("rt_data_file", help="Path to the high-frequency real-time data Excel file.")
    parser.add_argument("target_col", help="Name of the target column in the lab data to predict.")
    parser.add_argument("-o", "--output_file", required=True, help="Path to the output predictions Excel file.")

    args = parser.parse_args()

    # 1. Align Data
    print("Aligning data...")
    aligned_df = align_data(args.lab_data_file, args.rt_data_file)

    # 2. Drop NA values created by backward fill or other missing data issues
    aligned_df.dropna(inplace=True)
    if aligned_df.empty:
        raise ValueError("Aligned dataset is empty. Check alignment and missing values.")

    # 3. Feature Selection
    print("Selecting features...")
    selected_features = select_features(aligned_df, args.target_col, threshold=0.1)
    if not selected_features:
        raise ValueError("No features selected with correlation threshold. Try a lower threshold or check data.")

    X = aligned_df[selected_features]
    y = aligned_df[args.target_col]

    # 4. Data Splitting
    print("Splitting data...")
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(X, y)

    # 5. Data Scaling
    print("Scaling data...")
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_val_scaled = pd.DataFrame(scaler.transform(X_val), columns=X_val.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

    # 6. Optimize Models
    print("Optimizing SVR...")
    best_svr = optimize_svr(X_train_scaled, y_train, X_val_scaled, y_val)

    print("Optimizing PLS...")
    best_pls = optimize_pls(X_train_scaled, y_train, X_val_scaled, y_val)

    print("Optimizing LSTM...")
    best_lstm = optimize_lstm(X_train_scaled, y_train, X_val_scaled, y_val)

    # 7. Evaluate and Save Results
    print("Evaluating models on test set...")
    svr_preds, svr_rmse = evaluate_model(best_svr, X_test_scaled, y_test, model_type="sklearn")
    pls_preds, pls_rmse = evaluate_model(best_pls, X_test_scaled, y_test, model_type="sklearn")
    lstm_preds, lstm_rmse = evaluate_model(best_lstm, X_test_scaled, y_test, model_type="lstm")

    print(f"Test RMSE - SVR: {svr_rmse:.4f}, PLS: {pls_rmse:.4f}, LSTM: {lstm_rmse:.4f}")

    # Create results dataframe
    results_df = pd.DataFrame({
        'Actual': y_test.values,
        'SVR_Prediction': svr_preds,
        'PLS_Prediction': pls_preds,
        'LSTM_Prediction': lstm_preds
    })

    # Add timestamps if possible
    # Retrieve the timestamp column
    time_col = find_timestamp_column(aligned_df)
    if time_col:
        # Get test set timestamps
        test_timestamps = aligned_df.loc[y_test.index][time_col].values
        results_df.insert(0, time_col, test_timestamps)

    # Save to Excel
    results_df.to_excel(args.output_file, index=False)
    print(f"Results saved to {args.output_file}")

if __name__ == "__main__":
    main()
