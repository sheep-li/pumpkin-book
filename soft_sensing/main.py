import argparse
import pandas as pd
import numpy as np
import torch
from sklearn.metrics import root_mean_squared_error
from sklearn.preprocessing import StandardScaler

from soft_sensing.data_utils import load_and_align_data, select_features, split_data
from soft_sensing.models import train_pls, train_svr, train_lstm, create_sequences

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Pipeline")
    parser.add_argument("lab_data_file", help="Path to lab data xlsx file")
    parser.add_argument("rt_data_file", help="Path to real-time data xlsx file")
    parser.add_argument("target_col", nargs='?', default=None, help="Target column name")
    parser.add_argument("-o", "--output_file", required=True, help="Path to output xlsx file")
    args = parser.parse_args()

    print("Loading and aligning data...")
    aligned_df, time_col = load_and_align_data(args.lab_data_file, args.rt_data_file)
    print(f"Data aligned. Total samples: {len(aligned_df)}")

    # Automatically identify target if not provided (e.g. the last numeric column)
    if args.target_col is None:
         numeric_cols = aligned_df.select_dtypes(include=[np.number]).columns.tolist()
         if not numeric_cols:
             raise ValueError("No numeric columns found to use as target.")
         target_col = numeric_cols[-1]
         print(f"No target column provided. Using '{target_col}' as default.")
    else:
         target_col = args.target_col

    if target_col not in aligned_df.columns:
        raise ValueError(f"Target column '{target_col}' not found in aligned data.")

    # Drop any NaNs in target or numeric columns before proceeding
    aligned_df = aligned_df.dropna(subset=[target_col])
    numeric_cols = aligned_df.select_dtypes(include=[np.number]).columns
    aligned_df = aligned_df.dropna(subset=numeric_cols)
    print(f"Samples after dropping NaNs: {len(aligned_df)}")

    if len(aligned_df) == 0:
        raise ValueError("Dataframe is empty after dropping NaNs.")

    print(f"Selecting features correlated with '{target_col}'...")
    selected_features = select_features(aligned_df, target_col, threshold=0.1)
    print(f"Selected {len(selected_features)} features.")

    if len(selected_features) == 0:
        raise ValueError("No features selected. Try lowering correlation threshold or check data.")

    print("Splitting data...")
    (X_train, y_train), (X_val, y_val), (X_test, y_test), test_times = split_data(
        aligned_df, target_col, time_col, selected_features
    )

    print(f"Train samples: {len(X_train)}, Val samples: {len(X_val)}, Test samples: {len(X_test)}")

    # Scale the features
    print("Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    results_df = pd.DataFrame({
        'Time': test_times,
        'True_Value': y_test
    })

    metrics = []

    # Train PLS
    print("Training PLS...")
    pls_model = train_pls(X_train_scaled, y_train, X_val_scaled, y_val)
    pls_preds = pls_model.predict(X_test_scaled).flatten()
    pls_rmse = root_mean_squared_error(y_test, pls_preds)
    results_df['PLS_Pred'] = pls_preds
    metrics.append({'Model': 'PLS', 'Test_RMSE': pls_rmse})
    print(f"PLS Test RMSE: {pls_rmse:.4f}")

    # Train SVR
    print("Training SVR...")
    svr_model = train_svr(X_train_scaled, y_train, X_val_scaled, y_val)
    svr_preds = svr_model.predict(X_test_scaled)
    svr_rmse = root_mean_squared_error(y_test, svr_preds)
    results_df['SVR_Pred'] = svr_preds
    metrics.append({'Model': 'SVR', 'Test_RMSE': svr_rmse})
    print(f"SVR Test RMSE: {svr_rmse:.4f}")

    # Train LSTM
    print("Training LSTM...")
    lstm_model, seq_len = train_lstm(X_train_scaled, y_train, X_val_scaled, y_val)

    if lstm_model is not None:
        # For testing LSTM, we need sequences.
        # To predict on X_test, we need the preceding seq_len-1 samples + current sample.
        # We can create a continuous test set including the end of val set.

        # We need seq_len - 1 past samples to predict the first test sample.
        past_samples_needed = seq_len - 1

        if past_samples_needed > 0 and len(X_val_scaled) >= past_samples_needed:
            X_test_extended = np.vstack((X_val_scaled[-past_samples_needed:], X_test_scaled))
            y_test_extended = np.concatenate((y_val[-past_samples_needed:], y_test))
        else:
            # Fallback if val set is smaller than seq_len - 1, which shouldn't happen usually
            X_test_extended = X_test_scaled
            y_test_extended = y_test

        X_test_seq, y_test_seq = create_sequences(X_test_extended, y_test_extended, seq_len)

        # If we didn't have enough past samples to predict the first few test points, pad results_df
        if len(X_test_seq) < len(X_test):
             missing = len(X_test) - len(X_test_seq)
             padding = np.full(missing, np.nan)
        else:
             padding = []

        if len(X_test_seq) > 0:
            X_test_tensor = torch.tensor(X_test_seq, dtype=torch.float32)

        with torch.no_grad():
             lstm_preds = lstm_model(X_test_tensor).numpy().flatten()

        # Use padded predictions in case sequences weren't enough to cover all test cases
        all_lstm_preds = np.concatenate((padding, lstm_preds)) if len(padding) > 0 else lstm_preds

        # Calculate RMSE only on the non-nan predictions
        if len(lstm_preds) > 0:
            lstm_rmse = root_mean_squared_error(y_test[len(y_test)-len(lstm_preds):], lstm_preds)
            metrics.append({'Model': 'LSTM', 'Test_RMSE': lstm_rmse})
            print(f"LSTM Test RMSE: {lstm_rmse:.4f}")
        else:
            print("LSTM prediction array is empty, cannot compute RMSE.")

        results_df['LSTM_Pred'] = all_lstm_preds
    else:
        print("LSTM model not trained (insufficient data).")

    metrics_df = pd.DataFrame(metrics)

    print(f"Saving results to {args.output_file}...")
    with pd.ExcelWriter(args.output_file) as writer:
        results_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print("Done.")

if __name__ == "__main__":
    main()
