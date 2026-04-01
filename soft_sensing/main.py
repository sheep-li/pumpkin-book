import argparse
import pandas as pd
import torch
from sklearn.metrics import root_mean_squared_error

from soft_sensing.data_processor import (
    load_and_align_data,
    sequential_split,
    perform_feature_selection
)
from soft_sensing.models import (
    train_tune_svr,
    train_tune_pls,
    train_tune_lstm,
    create_sequences
)

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Data Alignment and Modeling Pipeline")
    parser.add_argument("lab_data_file", help="Path to the laboratory data Excel file")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file")
    parser.add_argument("-o", "--output_file", required=True, help="Path to the output Excel file")
    args = parser.parse_args()

    print("Loading and aligning data...")
    df_merged, time_col = load_and_align_data(args.lab_data_file, args.rt_data_file)

    # Identify target column (the non-time column from the lab data)
    # Re-reading lab file just to get original columns
    df_lab_raw = pd.read_excel(args.lab_data_file)
    lab_cols = list(df_lab_raw.columns)
    lab_cols.remove(time_col)

    if len(lab_cols) == 0:
        raise ValueError("No target column found in the laboratory data file.")
    target_col = lab_cols[0]
    print(f"Detected target column: {target_col}")

    print("Splitting data sequentially...")
    train_df, val_df, test_df = sequential_split(df_merged, target_col)

    print("Performing feature selection...")
    selected_features = perform_feature_selection(train_df, target_col, time_col)
    print(f"Selected features ({len(selected_features)}): {selected_features}")

    if not selected_features:
        raise ValueError("No features selected. All correlations are below the threshold.")

    # Prepare X and y
    X_train = train_df[selected_features]
    y_train = train_df[target_col]
    X_val = val_df[selected_features]
    y_val = val_df[target_col]
    X_test = test_df[selected_features]
    y_test = test_df[target_col]

    # SVR
    print("Training and tuning SVR...")
    svr_model = train_tune_svr(X_train, y_train, X_val, y_val)
    svr_preds = svr_model.predict(X_test)
    svr_rmse = root_mean_squared_error(y_test, svr_preds)
    print(f"SVR Test RMSE: {svr_rmse:.4f}")

    # PLS
    print("Training and tuning PLS...")
    pls_model = train_tune_pls(X_train, y_train, X_val, y_val)
    pls_preds = pls_model.predict(X_test).flatten()
    pls_rmse = root_mean_squared_error(y_test, pls_preds)
    print(f"PLS Test RMSE: {pls_rmse:.4f}")

    # LSTM
    print("Training and tuning PyTorch LSTM...")
    lstm_model, lstm_params, scaler_X, scaler_y = train_tune_lstm(X_train, y_train, X_val, y_val)

    seq_length = lstm_params['seq_length']

    # Prepare test data for LSTM
    X_test_scaled = pd.DataFrame(scaler_X.transform(X_test), columns=X_test.columns)
    y_test_scaled = pd.Series(scaler_y.transform(y_test.values.reshape(-1, 1)).flatten(), name=y_test.name)

    X_seq_test, y_seq_test = create_sequences(X_test_scaled, y_test_scaled, seq_length)

    lstm_preds = []
    if len(X_seq_test) > 0:
        lstm_model.eval()
        with torch.no_grad():
            preds_scaled = lstm_model(torch.Tensor(X_seq_test)).numpy()
            # Inverse transform predictions
            lstm_preds = scaler_y.inverse_transform(preds_scaled).flatten()

        # Inverse transform actuals for RMSE calculation (or use original y_test values from the sequence indices)
        y_test_lstm_actual = y_test.iloc[seq_length:].values
        lstm_rmse = root_mean_squared_error(y_test_lstm_actual, lstm_preds)
        print(f"LSTM Test RMSE: {lstm_rmse:.4f}")
    else:
        print("Not enough test data to evaluate LSTM with the selected sequence length.")
        lstm_rmse = None

    # Prepare results
    results_df = test_df[[time_col, target_col]].copy().reset_index(drop=True)
    results_df['SVR_Predictions'] = svr_preds
    results_df['PLS_Predictions'] = pls_preds

    # LSTM predictions are shorter due to sequence length
    lstm_preds_padded = [None] * seq_length + list(lstm_preds) if len(X_seq_test) > 0 else [None] * len(results_df)
    results_df['LSTM_Predictions'] = lstm_preds_padded

    # Create a metrics dataframe
    metrics = {
        'Model': ['SVR', 'PLS', 'LSTM'],
        'RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    }
    metrics_df = pd.DataFrame(metrics)

    # Save to Excel
    print(f"Saving results to {args.output_file}...")
    with pd.ExcelWriter(args.output_file) as writer:
        results_df.to_excel(writer, sheet_name='Test_Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print("Done!")

if __name__ == "__main__":
    main()
