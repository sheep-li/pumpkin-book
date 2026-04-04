import argparse
import pandas as pd
import numpy as np
import os
from sklearn.metrics import mean_squared_error
from soft_sensing.data_processor import align_data, split_data, select_features
from soft_sensing.models import train_svr, train_pls, train_lstm

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Pipeline")
    parser.add_argument("lab_data", help="Path to laboratory data Excel file")
    parser.add_argument("rt_data", help="Path to real-time data Excel file")
    parser.add_argument("-o", "--output", required=True, help="Path to output Excel file")

    args = parser.parse_args()

    print("Loading data...")
    lab_df = pd.read_excel(args.lab_data)
    rt_df = pd.read_excel(args.rt_data)

    print("Aligning data...")
    merged_df, time_col = align_data(lab_df, rt_df)

    # Identify target column: assuming it's the first numeric column from lab data
    # (Excluding the time column itself)
    lab_numeric_cols = lab_df.select_dtypes(include=[np.number]).columns.tolist()
    target_cols = [col for col in lab_numeric_cols if col != time_col]

    if not target_cols:
        raise ValueError("Could not identify target column from laboratory data.")

    target_col = target_cols[0]
    print(f"Target column identified as: {target_col}")

    print("Splitting data...")
    train_df, val_df, test_df = split_data(merged_df)

    print("Selecting features...")
    selected_features = select_features(train_df, target_col, exclude_cols=[time_col])
    print(f"Selected features: {selected_features}")

    if not selected_features:
        raise ValueError("No features selected (all correlations <= 0.1).")

    X_train = train_df[selected_features]
    y_train = train_df[target_col]
    X_val = val_df[selected_features]
    y_val = val_df[target_col]
    X_test = test_df[selected_features]
    y_test = test_df[target_col]

    print("Training SVR...")
    svr_model, svr_val_rmse = train_svr(X_train, y_train, X_val, y_val)
    print("Training PLS...")
    pls_model, pls_val_rmse = train_pls(X_train, y_train, X_val, y_val)
    print("Training LSTM...")
    lstm_model, lstm_val_rmse = train_lstm(X_train, y_train, X_val, y_val)

    print("Evaluating on test set...")
    results = pd.DataFrame()
    results[time_col] = test_df[time_col].values
    results['Actual'] = y_test.values

    metrics = []

    # SVR Predictions
    if svr_model is not None:
        svr_preds = svr_model.predict(X_test)
        results['SVR_Predicted'] = svr_preds
        svr_test_rmse = np.sqrt(mean_squared_error(y_test, svr_preds))
        metrics.append({'Model': 'SVR', 'Val_RMSE': svr_val_rmse, 'Test_RMSE': svr_test_rmse})

    # PLS Predictions
    if pls_model is not None:
        pls_preds = pls_model.predict(X_test).flatten()
        results['PLS_Predicted'] = pls_preds
        pls_test_rmse = np.sqrt(mean_squared_error(y_test, pls_preds))
        metrics.append({'Model': 'PLS', 'Val_RMSE': pls_val_rmse, 'Test_RMSE': pls_test_rmse})

    # LSTM Predictions
    if lstm_model is not None:
        lstm_preds = lstm_model.predict(X_test.values)
        results['LSTM_Predicted'] = lstm_preds
        lstm_test_rmse = np.sqrt(mean_squared_error(y_test, lstm_preds))
        metrics.append({'Model': 'LSTM', 'Val_RMSE': lstm_val_rmse, 'Test_RMSE': lstm_test_rmse})

    metrics_df = pd.DataFrame(metrics)

    print("Saving results...")
    with pd.ExcelWriter(args.output, engine='openpyxl') as writer:
        results.to_excel(writer, sheet_name='Test_Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Test_Metrics', index=False)

    print(f"Results successfully saved to {args.output}")

if __name__ == "__main__":
    main()
