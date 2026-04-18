import argparse
import pandas as pd
import numpy as np
from soft_sensing.data_processor import align_data, sequential_split, select_features
from soft_sensing.models import TraditionalModelOptimizer, LSTMOptimizer
from sklearn.metrics import root_mean_squared_error

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Data Alignment and Modeling Pipeline")
    parser.add_argument('lab_data', help="Path to the laboratory data Excel file")
    parser.add_argument('rt_data', help="Path to the real-time data Excel file")
    parser.add_argument('-o', '--output', required=True, help="Path for the output Excel file")
    parser.add_argument('-t', '--target', required=True, help="Name of the target column in the data")
    args = parser.parse_args()

    print(f"Loading data from {args.lab_data} and {args.rt_data}...")
    try:
        lab_df = pd.read_excel(args.lab_data)
        rt_df = pd.read_excel(args.rt_data)
    except Exception as e:
        print(f"Error loading Excel files: {e}")
        return

    print("Aligning data...")
    try:
        merged_df = align_data(lab_df, rt_df)
    except Exception as e:
        print(f"Error aligning data: {e}")
        return

    print(f"Splitting data, targeting '{args.target}'...")
    if args.target not in merged_df.columns:
        print(f"Error: Target column '{args.target}' not found in the merged data.")
        return

    train_df, val_df, test_df = sequential_split(merged_df, args.target)

    print("Selecting features...")
    selected_features = select_features(train_df, args.target)
    if not selected_features:
        print("No numerical features selected based on correlation threshold.")
        return

    print(f"Selected {len(selected_features)} features.")

    X_train, y_train = train_df[selected_features], train_df[args.target]
    X_val, y_val = val_df[selected_features], val_df[args.target]
    X_test, y_test = test_df[selected_features], test_df[args.target]

    results_df = test_df.copy()

    print("Training and optimizing models...")

    # SVR
    print("Optimizing SVR...")
    svr_opt = TraditionalModelOptimizer(model_type='svr')
    svr_opt.optimize(X_train, y_train, X_val, y_val)
    svr_preds = svr_opt.predict(X_test)
    svr_rmse = root_mean_squared_error(y_test, svr_preds)
    results_df['SVR_Predictions'] = svr_preds
    print(f"SVR Test RMSE: {svr_rmse:.4f}")

    # PLS
    print("Optimizing PLS...")
    pls_opt = TraditionalModelOptimizer(model_type='pls')
    pls_opt.optimize(X_train, y_train, X_val, y_val)
    pls_preds = pls_opt.predict(X_test)
    pls_rmse = root_mean_squared_error(y_test, pls_preds)
    results_df['PLS_Predictions'] = pls_preds
    print(f"PLS Test RMSE: {pls_rmse:.4f}")

    # LSTM
    print("Optimizing LSTM...")
    lstm_opt = LSTMOptimizer()
    lstm_opt.optimize(X_train, y_train, X_val, y_val)
    lstm_preds = lstm_opt.predict(X_test, y_test)

    # Drop NaNs from LSTM padding to calculate RMSE properly
    valid_indices = ~np.isnan(lstm_preds)
    if np.sum(valid_indices) > 0:
        lstm_rmse = root_mean_squared_error(y_test.iloc[valid_indices], lstm_preds[valid_indices])
    else:
        lstm_rmse = float('nan')

    results_df['LSTM_Predictions'] = lstm_preds
    print(f"LSTM Test RMSE: {lstm_rmse:.4f}")

    # Save results
    print(f"Saving test results to {args.output}...")

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output) as writer:
        results_df.to_excel(writer, sheet_name='Test_Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print("Pipeline complete.")

if __name__ == '__main__':
    main()
