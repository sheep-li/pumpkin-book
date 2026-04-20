import argparse
import sys
import os
import pandas as pd

# Append parent directory to sys.path for absolute imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from soft_sensing.data_processor import align_data, split_and_select_features
from soft_sensing.models import train_evaluate_svr, train_evaluate_pls, train_evaluate_lstm

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Pipeline")
    parser.add_argument("lab_data", help="Path to laboratory data Excel file")
    parser.add_argument("rt_data", help="Path to real-time data Excel file")
    parser.add_argument("-o", "--output", required=True, help="Path to output Excel file")
    args = parser.parse_args()

    # Read data
    lab_df = pd.read_excel(args.lab_data)
    rt_df = pd.read_excel(args.rt_data)

    # Process data
    print("Aligning data...")
    aligned_df, lab_time_col = align_data(lab_df, rt_df)

    # Assume target column is the one in lab_df that is not the time column
    target_candidates = [col for col in lab_df.columns if col != lab_time_col]
    if not target_candidates:
        raise ValueError("Could not find a target column in the laboratory data.")
    target_col = target_candidates[0]

    print(f"Splitting data and selecting features for target: {target_col}...")
    train_df, val_df, test_df, selected_features = split_and_select_features(aligned_df, target_col)

    print(f"Selected features: {selected_features}")

    train_X, train_y = train_df[selected_features], train_df[target_col]
    val_X, val_y = val_df[selected_features], val_df[target_col]
    test_X, test_y = test_df[selected_features], test_df[target_col]

    # Models
    print("Training SVR...")
    svr_model, svr_rmse, svr_preds = train_evaluate_svr(train_X, train_y, val_X, val_y, test_X, test_y)

    print("Training PLS...")
    pls_model, pls_rmse, pls_preds = train_evaluate_pls(train_X, train_y, val_X, val_y, test_X, test_y)

    print("Training LSTM...")
    lstm_model, lstm_rmse, lstm_preds = train_evaluate_lstm(train_X, train_y, val_X, val_y, test_X, test_y)

    print(f"\nResults:")
    print(f"SVR Test RMSE: {svr_rmse:.4f}")
    print(f"PLS Test RMSE: {pls_rmse:.4f}")
    print(f"LSTM Test RMSE: {lstm_rmse:.4f}")

    # Output predictions
    test_results_df = test_df.copy()
    test_results_df['SVR_Predictions'] = svr_preds
    test_results_df['PLS_Predictions'] = pls_preds
    test_results_df['LSTM_Predictions'] = lstm_preds

    metrics_df = pd.DataFrame({
        'Model': ['SVR', 'PLS', 'LSTM'],
        'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
    })

    with pd.ExcelWriter(args.output) as writer:
        test_results_df.to_excel(writer, sheet_name='Test_Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"Results saved to {args.output}")

if __name__ == "__main__":
    main()
