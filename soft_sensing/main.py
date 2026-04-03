import argparse
import pandas as pd
import numpy as np
from soft_sensing.data_processor import align_data, split_data, select_features
from soft_sensing.models import train_svr, train_pls, train_lstm

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Pipeline")
    parser.add_argument("lab_data", help="Path to the laboratory data .xlsx file")
    parser.add_argument("rt_data", help="Path to the real-time data .xlsx file")
    parser.add_argument("-o", "--output", help="Path to the output .xlsx file", required=True)

    args = parser.parse_args()

    print("Reading data...")
    lab_df = pd.read_excel(args.lab_data)
    rt_df = pd.read_excel(args.rt_data)

    print("Aligning data...")
    merged_df, time_col = align_data(lab_df, rt_df)

    print("Splitting data...")
    train_df, val_df, test_df = split_data(merged_df)

    # We assume the target is the first non-time column from the lab data
    # Let's find it safely
    lab_time_col_name = [col for col in lab_df.columns if col == time_col][0]
    possible_targets = [col for col in lab_df.columns if col != lab_time_col_name]
    if not possible_targets:
        raise ValueError("Could not identify target column in laboratory data.")
    target_col = possible_targets[0]

    print(f"Target column identified as: {target_col}")

    print("Selecting features...")
    features = select_features(train_df, target_col, time_col)
    print(f"Selected {len(features)} features: {features}")

    if not features:
        raise ValueError("No features selected. Try a lower correlation threshold.")

    X_train = train_df[features].values
    y_train = train_df[target_col].values

    X_val = val_df[features].values
    y_val = val_df[target_col].values

    X_test = test_df[features].values
    y_test = test_df[target_col].values

    print("Training SVR...")
    svr_model, svr_params = train_svr(X_train, y_train, X_val, y_val)
    print(f"Best SVR params: {svr_params}")

    print("Training PLS...")
    pls_model, pls_params = train_pls(X_train, y_train, X_val, y_val)
    print(f"Best PLS params: {pls_params}")

    print("Training LSTM...")
    lstm_model, lstm_params = train_lstm(X_train, y_train, X_val, y_val)
    print(f"Best LSTM params: {lstm_params}")

    print("Evaluating models on test set...")

    # SVR Predictions
    svr_preds = svr_model.predict(X_test)
    svr_rmse = np.sqrt(np.mean((y_test - svr_preds)**2))
    print(f"SVR Test RMSE: {svr_rmse:.4f}")

    # PLS Predictions
    pls_preds = pls_model.predict(X_test).flatten()
    pls_rmse = np.sqrt(np.mean((y_test - pls_preds)**2))
    print(f"PLS Test RMSE: {pls_rmse:.4f}")

    # LSTM Predictions
    lstm_preds = lstm_model.predict(X_test)

    # Filter out NaNs for RMSE calculation (first few elements are NaN due to sequence length)
    valid_idx = ~np.isnan(lstm_preds)
    if valid_idx.sum() > 0:
        lstm_rmse = np.sqrt(np.mean((y_test[valid_idx] - lstm_preds[valid_idx])**2))
    else:
        lstm_rmse = float('nan')
    print(f"LSTM Test RMSE: {lstm_rmse:.4f}")

    print(f"Saving results to {args.output}...")

    results_df = pd.DataFrame({
        'Time': test_df[time_col].values,
        'Actual': y_test,
        'SVR_Pred': svr_preds,
        'PLS_Pred': pls_preds,
        'LSTM_Pred': lstm_preds
    })

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output, engine='openpyxl') as writer:
        results_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print("Done!")

if __name__ == "__main__":
    main()
