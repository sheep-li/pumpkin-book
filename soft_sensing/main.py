import argparse
import pandas as pd
import numpy as np

from soft_sensing.data_processor import align_data, select_features, split_data, find_time_column
from soft_sensing.models import SVRModel, PLSModel, LSTMModel, root_mean_squared_error

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Data Alignment and Modeling Pipeline")
    parser.add_argument("lab_data", help="Path to laboratory data file (.xlsx)")
    parser.add_argument("rt_data", help="Path to real-time data file (.xlsx)")
    parser.add_argument("-o", "--output", default="output.xlsx", help="Path to output file (.xlsx)")

    args = parser.parse_args()

    print("Loading data...")
    try:
        lab_df = pd.read_excel(args.lab_data)
        rt_df = pd.read_excel(args.rt_data)
    except Exception as e:
        print(f"Error reading Excel files: {e}")
        return

    print("Aligning data...")
    merged_df, time_col = align_data(lab_df, rt_df)

    # We need a target column. Let's assume the target column is the first numeric column
    # from the lab_df that isn't the time column.
    # Alternatively, the lab data typically only has the target and time.
    # Let's find numeric columns from lab_data
    lab_cols = [col for col in lab_df.columns if col != time_col]
    numeric_lab_cols = lab_df[lab_cols].select_dtypes(include=[np.number]).columns.tolist()

    if not numeric_lab_cols:
        print("No numeric target column found in lab data.")
        return

    target_col = numeric_lab_cols[0]
    print(f"Using target column: {target_col}")

    print("Splitting data into train/val/test...")
    train_df, val_df, test_df = split_data(merged_df)

    print("Selecting features based on training data...")
    selected_features = select_features(train_df, target_col)
    print(f"Selected {len(selected_features)} features.")

    if not selected_features:
        print("No features selected with |correlation| > 0.1. Using all numeric features.")
        numeric_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
        numeric_cols.remove(target_col)
        selected_features = numeric_cols

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values

    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values

    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    print("Training SVR...")
    svr = SVRModel()
    svr_val_rmse = svr.train(X_train, y_train, X_val, y_val)
    svr_preds = svr.predict(X_test)
    svr_test_rmse = root_mean_squared_error(y_test, svr_preds)

    print("Training PLS...")
    pls = PLSModel()
    pls_val_rmse = pls.train(X_train, y_train, X_val, y_val)
    pls_preds = pls.predict(X_test)
    pls_test_rmse = root_mean_squared_error(y_test, pls_preds)

    print("Training PyTorch LSTM...")
    lstm = LSTMModel()
    lstm_val_rmse = lstm.train(X_train, y_train, X_val, y_val)
    lstm_preds = lstm.predict(X_test)
    lstm_test_rmse = root_mean_squared_error(y_test, lstm_preds)

    print("\n--- Test Results ---")
    print(f"SVR Test RMSE:  {svr_test_rmse:.4f}")
    print(f"PLS Test RMSE:  {pls_test_rmse:.4f}")
    print(f"LSTM Test RMSE: {lstm_test_rmse:.4f}")

    # Save results to Excel
    test_results_df = test_df[[time_col, target_col]].copy()
    test_results_df.rename(columns={target_col: 'Actual'}, inplace=True)
    test_results_df['SVR_Predict'] = svr_preds
    test_results_df['PLS_Predict'] = pls_preds
    test_results_df['LSTM_Predict'] = lstm_preds

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_test_rmse, pls_test_rmse, lstm_test_rmse]
    })

    print(f"\nSaving results to {args.output}...")
    with pd.ExcelWriter(args.output) as writer:
        test_results_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print("Done!")

if __name__ == "__main__":
    main()
