import argparse
import pandas as pd
import numpy as np
import torch
import warnings

# Suppress sklearn/torch warnings for clean output
warnings.filterwarnings('ignore')

from soft_sensing.alignment import align_data
from soft_sensing.dataset import split_data, feature_selection
from soft_sensing.models import train_svr, train_pls, train_lstm, get_rmse, create_sequences

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Pipeline")
    parser.add_argument('lab_data_file', type=str, help="Path to laboratory data Excel file")
    parser.add_argument('rt_data_file', type=str, help="Path to real-time data Excel file")
    parser.add_argument('target_col', nargs='?', type=str, default='target_var', help="Name of the target column in laboratory data")
    parser.add_argument('-o', '--output', type=str, required=True, help="Path to output Excel file")

    args = parser.parse_args()

    print(f"Loading data from {args.lab_data_file} and {args.rt_data_file}...")
    try:
        lab_df = pd.read_excel(args.lab_data_file)
        rt_df = pd.read_excel(args.rt_data_file)
    except Exception as e:
        print(f"Error reading Excel files: {e}")
        return

    if args.target_col not in lab_df.columns:
        print(f"Error: Target column '{args.target_col}' not found in laboratory data.")
        return

    # 1. Align Data
    print("Aligning data based on timestamps...")
    try:
        aligned_df, time_col = align_data(lab_df, rt_df)
    except Exception as e:
        print(f"Error aligning data: {e}")
        return

    print(f"Data aligned. Total samples: {len(aligned_df)}")

    # Preprocess: drop rows where target is NaN
    aligned_df = aligned_df.dropna(subset=[args.target_col])

    # Optionally fill forward/backward other missing values
    aligned_df = aligned_df.ffill().bfill()

    # 2. Split Data
    print("Splitting data into train/val/test sets...")
    train_df, val_df, test_df = split_data(aligned_df)

    # 3. Feature Selection
    print("Performing feature selection based on Pearson correlation on training set...")
    try:
        selected_features = feature_selection(train_df, args.target_col, time_col)
    except Exception as e:
        print(f"Error during feature selection: {e}")
        return

    print(f"Selected features ({len(selected_features)}): {selected_features}")

    # Prepare datasets
    X_train = train_df[selected_features].values
    y_train = train_df[args.target_col].values

    X_val = val_df[selected_features].values
    y_val = val_df[args.target_col].values

    X_test = test_df[selected_features].values
    y_test = test_df[args.target_col].values

    # 4. Model Training & Evaluation
    results = []
    predictions_df = test_df[[time_col, args.target_col]].copy()
    predictions_df = predictions_df.rename(columns={args.target_col: 'Actual'})

    print("Training SVR...")
    svr_model = train_svr(X_train, y_train, X_val, y_val)
    svr_preds = svr_model.predict(X_test)
    svr_rmse = get_rmse(y_test, svr_preds)
    results.append({'Model': 'SVR', 'RMSE': svr_rmse})
    predictions_df['SVR_Pred'] = svr_preds

    print("Training PLS...")
    pls_model = train_pls(X_train, y_train, X_val, y_val)
    pls_preds = pls_model.predict(X_test).ravel()
    pls_rmse = get_rmse(y_test, pls_preds)
    results.append({'Model': 'PLS', 'RMSE': pls_rmse})
    predictions_df['PLS_Pred'] = pls_preds

    print("Training LSTM...")
    lstm_model, scaler_X, scaler_y, seq_len = train_lstm(X_train, y_train, X_val, y_val, X_test, y_test)

    # For LSTM testing, we need to create sequences from test data.
    # To predict the first test sample correctly, we actually need seq_len samples from the end of val set
    X_test_extended = np.vstack((X_val[-seq_len:], X_test))
    y_test_extended = np.concatenate((y_val[-seq_len:], y_test))

    X_test_ext_scaled = scaler_X.transform(X_test_extended)
    y_test_ext_scaled = scaler_y.transform(y_test_extended.reshape(-1, 1)).reshape(-1)

    X_test_seq, _ = create_sequences(X_test_ext_scaled, y_test_ext_scaled, seq_len)

    lstm_model.eval()
    with torch.no_grad():
        lstm_preds_scaled = lstm_model(torch.tensor(X_test_seq, dtype=torch.float32)).numpy()

    lstm_preds = scaler_y.inverse_transform(lstm_preds_scaled).reshape(-1)

    # Only evaluate on the actual test set indices (create_sequences creates len(X) - seq_len windows, which equals exactly len(X_test))
    lstm_rmse = get_rmse(y_test, lstm_preds)
    results.append({'Model': 'LSTM', 'RMSE': lstm_rmse})
    predictions_df['LSTM_Pred'] = lstm_preds

    # 5. Output to Excel
    print(f"Writing results to {args.output}...")
    metrics_df = pd.DataFrame(results)

    with pd.ExcelWriter(args.output, engine='openpyxl') as writer:
        aligned_df.to_excel(writer, sheet_name='Aligned_Data', index=False)
        predictions_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print("Pipeline completed successfully!")

if __name__ == "__main__":
    main()
