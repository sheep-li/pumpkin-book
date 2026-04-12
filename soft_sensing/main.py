import argparse
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error
from soft_sensing.data_processor import align_data, split_data, select_features
from soft_sensing.models import train_svr, train_pls, train_lstm
import warnings

warnings.filterwarnings("ignore")

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Data Alignment and Modeling Pipeline")
    parser.add_argument('lab_data_file', type=str, help="Path to lab data excel file")
    parser.add_argument('rt_data_file', type=str, help="Path to real-time data excel file")
    parser.add_argument('-o', '--output_file', type=str, default='output.xlsx', help="Output excel file path")
    parser.add_argument('-t', '--target_col', type=str, required=True, help="Target column name")

    args = parser.parse_args()

    print(f"Reading lab data from {args.lab_data_file}...")
    lab_df = pd.read_excel(args.lab_data_file)
    print(f"Reading real-time data from {args.rt_data_file}...")
    rt_df = pd.read_excel(args.rt_data_file)

    print("Aligning data...")
    merged_df = align_data(lab_df, rt_df)
    print(f"Merged data shape: {merged_df.shape}")

    if args.target_col not in merged_df.columns:
        raise ValueError(f"Target column '{args.target_col}' not found in merged data")

    print("Splitting data into train, val, test...")
    train_df, val_df, test_df = split_data(merged_df)

    print("Selecting features...")
    selected_features = select_features(train_df, args.target_col, threshold=0.1)
    print(f"Selected {len(selected_features)} features: {selected_features}")

    X_train = train_df[selected_features].values
    y_train = train_df[args.target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[args.target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[args.target_col].values

    print("Training SVR...")
    svr_model = train_svr(X_train, y_train, X_val, y_val)
    svr_preds = svr_model.predict(X_test)
    svr_rmse = np.sqrt(mean_squared_error(y_test, svr_preds))
    print(f"SVR Test RMSE: {svr_rmse:.4f}")

    print("Training PLS...")
    pls_model = train_pls(X_train, y_train, X_val, y_val)
    pls_preds = pls_model.predict(X_test).flatten()
    pls_rmse = np.sqrt(mean_squared_error(y_test, pls_preds))
    print(f"PLS Test RMSE: {pls_rmse:.4f}")

    print("Training LSTM...")
    lstm_model = train_lstm(X_train, y_train, X_val, y_val)
    lstm_preds = lstm_model.predict(X_test)
    lstm_rmse = np.sqrt(mean_squared_error(y_test, lstm_preds))
    print(f"LSTM Test RMSE: {lstm_rmse:.4f}")

    # Save predictions to output file
    output_df = test_df.copy()
    output_df['SVR_Predictions'] = svr_preds
    output_df['PLS_Predictions'] = pls_preds
    output_df['LSTM_Predictions'] = lstm_preds

    # Also save metrics
    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    print(f"Saving output to {args.output_file}...")
    with pd.ExcelWriter(args.output_file) as writer:
        output_df.to_excel(writer, sheet_name='Test_Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print("Pipeline completed successfully!")

if __name__ == "__main__":
    main()
