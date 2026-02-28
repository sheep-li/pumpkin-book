import logging
import argparse
import pandas as pd
import numpy as np
from sklearn.metrics import root_mean_squared_error
import torch
from data_processor import load_and_align_data, select_features
from models import split_data, optimize_and_train_svr, optimize_and_train_pls, optimize_and_train_lstm, create_sequences

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def evaluate_models(svr_model, pls_model, lstm_model, seq_length,
                   X_test, y_test, scaler_y, test_ts, y_test_raw):
    """
    Evaluates SVR, PLS, and LSTM on the test set and calculates RMSE.
    """
    logging.info("Evaluating models on test set...")

    # Evaluate SVR
    svr_preds_scaled = svr_model.predict(X_test)
    svr_preds = scaler_y.inverse_transform(svr_preds_scaled.reshape(-1, 1)).ravel()
    svr_rmse = root_mean_squared_error(y_test_raw, svr_preds)
    logging.info(f"SVR Test RMSE: {svr_rmse:.4f}")

    # Evaluate PLS
    pls_preds_scaled = pls_model.predict(X_test).ravel()
    pls_preds = scaler_y.inverse_transform(pls_preds_scaled.reshape(-1, 1)).ravel()
    pls_rmse = root_mean_squared_error(y_test_raw, pls_preds)
    logging.info(f"PLS Test RMSE: {pls_rmse:.4f}")

    # Evaluate LSTM
    # We need to construct test sequences. To do this properly without losing
    # the first `seq_length` samples of the test set, we would typically need
    # the last `seq_length` samples of the validation set to prepend to X_test.
    # For simplicity in this implementation, we will just use X_test and accept
    # that we can't predict the first `seq_length` test samples.
    if len(X_test) > seq_length:
        X_test_seq, y_test_seq_scaled = create_sequences(X_test, y_test, seq_length)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        test_tensor_x = torch.Tensor(X_test_seq).to(device)

        lstm_model.eval()
        with torch.no_grad():
            lstm_preds_scaled = lstm_model(test_tensor_x).cpu().numpy()

        lstm_preds = scaler_y.inverse_transform(lstm_preds_scaled).ravel()

        # Align ground truth for LSTM (since we lost `seq_length - 1` samples)
        y_test_raw_lstm = y_test_raw[seq_length - 1:]
        test_ts_lstm = test_ts[seq_length - 1:]

        lstm_rmse = root_mean_squared_error(y_test_raw_lstm, lstm_preds)
        logging.info(f"LSTM Test RMSE: {lstm_rmse:.4f}")
    else:
        logging.warning("Test set too small for LSTM evaluation.")
        lstm_preds = np.array([])
        lstm_rmse = float('nan')
        test_ts_lstm = np.array([])
        y_test_raw_lstm = np.array([])

    return {
        'svr': {'preds': svr_preds, 'rmse': svr_rmse, 'ts': test_ts, 'y_true': y_test_raw},
        'pls': {'preds': pls_preds, 'rmse': pls_rmse, 'ts': test_ts, 'y_true': y_test_raw},
        'lstm': {'preds': lstm_preds, 'rmse': lstm_rmse, 'ts': test_ts_lstm, 'y_true': y_test_raw_lstm}
    }


def save_results(results_dict, output_file='test_results.xlsx'):
    """
    Saves predictions and RMSE results to an Excel file.
    """
    logging.info(f"Saving results to {output_file}...")

    with pd.ExcelWriter(output_file) as writer:
        for model_name, res in results_dict.items():
            if len(res['preds']) > 0:
                df = pd.DataFrame({
                    'Timestamp': res['ts'],
                    'True_Value': res['y_true'],
                    'Predicted_Value': res['preds']
                })
                # We can save RMSE as a comment or in a separate row,
                # here we'll just save it as a separate column but it will be duplicated.
                # Better approach: write it to a summary sheet.
                df.to_excel(writer, sheet_name=model_name.upper(), index=False)

        # Save summary
        summary_df = pd.DataFrame([
            {'Model': 'SVR', 'RMSE': results_dict['svr']['rmse']},
            {'Model': 'PLS', 'RMSE': results_dict['pls']['rmse']},
            {'Model': 'LSTM', 'RMSE': results_dict['lstm']['rmse']}
        ])
        summary_df.to_excel(writer, sheet_name='Summary', index=False)

    logging.info("Results saved successfully.")


def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Pipeline")
    parser.add_argument("--lab", type=str, required=True, help="Path to lab data xlsx")
    parser.add_argument("--realtime", type=str, required=True, help="Path to realtime data xlsx")
    parser.add_argument("--target", type=str, required=True, help="Target column name to predict")
    args = parser.parse_args()

    # 1. Load and align
    aligned_df, ts_col = load_and_align_data(args.lab, args.realtime)

    # 2. Select features
    selected_features = select_features(aligned_df, target_col=args.target, ts_col=ts_col)
    if not selected_features:
        logging.error("No features selected. Exiting.")
        return

    # 3. Split and scale data
    (X_train, y_train, X_val, y_val, X_test, y_test,
     scaler_X, scaler_y, test_ts, y_test_raw) = split_data(
        aligned_df, ts_col, selected_features, args.target
    )

    # 4. Train Models
    svr_model = optimize_and_train_svr(X_train, y_train, X_val, y_val)
    pls_model = optimize_and_train_pls(X_train, y_train, X_val, y_val)
    lstm_model, seq_length = optimize_and_train_lstm(X_train, y_train, X_val, y_val)

    # 5. Evaluate Models
    results = evaluate_models(
        svr_model, pls_model, lstm_model, seq_length,
        X_test, y_test, scaler_y, test_ts, y_test_raw
    )

    # 6. Save results
    save_results(results)


if __name__ == "__main__":
    main()
