import argparse
import pandas as pd
import numpy as np
from soft_sensing.data_processor import align_data, split_data, select_features
from soft_sensing.models import SVRModel, PLSModel, LSTMModel
from sklearn.metrics import mean_squared_error

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Data Pipeline")
    parser.add_argument("lab_data", help="Path to laboratory data xlsx file")
    parser.add_argument("rt_data", help="Path to real-time data xlsx file")
    parser.add_argument("-o", "--output", required=True, help="Path to output test results xlsx file")

    args = parser.parse_args()

    print("Aligning data...")
    aligned_df, time_col = align_data(args.lab_data, args.rt_data)
    print(f"Data aligned. Shape: {aligned_df.shape}")

    # Infer target column (assume it's the non-time column from lab_data)
    lab_df = pd.read_excel(args.lab_data)
    possible_targets = [col for col in lab_df.columns if col != time_col and pd.api.types.is_numeric_dtype(lab_df[col])]
    if not possible_targets:
        raise ValueError("Could not find a numeric target column in lab data.")
    target_col = possible_targets[0]
    print(f"Target column inferred as: {target_col}")

    print("Splitting data...")
    train_df, val_df, test_df = split_data(aligned_df)

    print("Selecting features based on training data...")
    selected_features = select_features(train_df, target_col, time_col)
    print(f"Selected {len(selected_features)} features: {selected_features}")

    if len(selected_features) == 0:
        raise ValueError("No valid features selected based on correlation threshold.")

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values

    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values

    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    results = {'True': y_test}
    metrics = {}

    # SVR
    print("Training SVR...")
    svr = SVRModel()
    svr.optimize_and_train(X_train, y_train, X_val, y_val)
    preds_svr = svr.predict(X_test)
    results['SVR_Pred'] = preds_svr
    metrics['SVR_RMSE'] = np.sqrt(mean_squared_error(y_test, preds_svr))

    # PLS
    print("Training PLS...")
    pls = PLSModel()
    pls.optimize_and_train(X_train, y_train, X_val, y_val)
    preds_pls = pls.predict(X_test)
    results['PLS_Pred'] = preds_pls
    metrics['PLS_RMSE'] = np.sqrt(mean_squared_error(y_test, preds_pls))

    # LSTM
    print("Training LSTM...")
    lstm = LSTMModel()
    lstm.optimize_and_train(X_train, y_train, X_val, y_val)
    preds_lstm = lstm.predict(X_test)
    results['LSTM_Pred'] = preds_lstm
    metrics['LSTM_RMSE'] = np.sqrt(mean_squared_error(y_test, preds_lstm))

    # Report metrics
    print("\n--- Test Results (RMSE) ---")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")

    # Save results
    results_df = pd.DataFrame(results)
    # Add a row for RMSE or save separately
    # For simplicity, we just save the predictions.
    # We can also add a sheet with metrics if desired.
    with pd.ExcelWriter(args.output) as writer:
        results_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df = pd.DataFrame([metrics])
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"\nResults saved to {args.output}")

if __name__ == "__main__":
    main()
