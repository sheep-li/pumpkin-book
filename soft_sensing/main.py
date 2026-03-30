import argparse
import pandas as pd
from sklearn.metrics import root_mean_squared_error
from soft_sensing.data_processor import load_and_align_data, split_data
from soft_sensing.feature_selector import select_features
from soft_sensing.models import train_svr, train_pls, train_lstm

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Data Alignment and Modeling Pipeline")
    parser.add_argument('lab_data_file', help="Path to laboratory data Excel file")
    parser.add_argument('rt_data_file', help="Path to real-time data Excel file")
    parser.add_argument('-o', '--output', required=True, help="Path to save output test results Excel file")
    args = parser.parse_args()

    print("Loading and aligning data...")
    merged_df, time_col = load_and_align_data(args.lab_data_file, args.rt_data_file)

    # Identify target column: Assuming the first numeric column from lab data (that isn't time) is the target
    lab_df = pd.read_excel(args.lab_data_file)
    numeric_cols = lab_df.select_dtypes(include=['number']).columns
    target_col = [col for col in numeric_cols if col != time_col][0]

    print(f"Detected Target Column: {target_col}")
    print("Splitting data into 70% Train, 15% Val, 15% Test...")
    train_df, val_df, test_df = split_data(merged_df, 0.7, 0.15, 0.15)

    print("Selecting features on training set...")
    selected_features = select_features(train_df, target_col, threshold=0.1)

    # We must not include the time column in features
    if time_col in selected_features:
        selected_features.remove(time_col)

    print(f"Selected {len(selected_features)} features.")

    X_train = train_df[selected_features]
    y_train = train_df[target_col]

    X_val = val_df[selected_features]
    y_val = val_df[target_col]

    X_test = test_df[selected_features]
    y_test = test_df[target_col]

    print("Training SVR...")
    svr_model = train_svr(X_train, y_train, X_val, y_val)

    print("Training PLS...")
    pls_model = train_pls(X_train, y_train, X_val, y_val)

    print("Training LSTM...")
    lstm_predictor = train_lstm(X_train, y_train, X_val, y_val)

    print("Evaluating models on Test Set...")
    svr_preds = svr_model.predict(X_test)
    pls_preds = pls_model.predict(X_test)
    lstm_preds = lstm_predictor.predict(X_test)

    svr_rmse = root_mean_squared_error(y_test, svr_preds)
    pls_rmse = root_mean_squared_error(y_test, pls_preds)
    lstm_rmse = root_mean_squared_error(y_test, lstm_preds)

    print(f"SVR Test RMSE: {svr_rmse:.4f}")
    print(f"PLS Test RMSE: {pls_rmse:.4f}")
    print(f"LSTM Test RMSE: {lstm_rmse:.4f}")

    # Prepare output file
    output_df = test_df.copy()
    output_df['SVR_Predictions'] = svr_preds
    # Pls predict returns 2d array sometimes, flatten before assignment
    output_df['PLS_Predictions'] = pls_preds.flatten()
    output_df['LSTM_Predictions'] = lstm_preds

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output) as writer:
        output_df.to_excel(writer, sheet_name='Test_Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Results saved to {args.output}")

if __name__ == "__main__":
    main()
