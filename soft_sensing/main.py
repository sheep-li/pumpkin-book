import argparse
import pandas as pd
import sys
import os

from data_processing import load_data, detect_time_column, align_data, select_features, split_data
from models import optimize_lstm, optimize_svr, optimize_pls, evaluate_model

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Data Alignment and Modeling Tool")
    parser.add_argument("lab_data", help="Path to laboratory data file (.xlsx)")
    parser.add_argument("rt_data", help="Path to real-time data file (.xlsx)")
    parser.add_argument("target_col", nargs="?", default=None, help="Target column name in laboratory data. If not provided, takes the first non-time column.")
    parser.add_argument("-o", "--output", required=True, help="Path to output test results file (.xlsx)")

    args = parser.parse_args()

    print(f"Loading data...")
    lab_df = load_data(args.lab_data)
    rt_df = load_data(args.rt_data)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    print(f"Detected time columns - Lab: {lab_time_col}, RT: {rt_time_col}")

    print(f"Aligning data...")
    aligned_df = align_data(lab_df, rt_df, lab_time_col, rt_time_col)

    # Drop rows with NaN values after alignment to ensure clean data for modeling
    aligned_df = aligned_df.dropna().reset_index(drop=True)
    if len(aligned_df) == 0:
        print("Error: Aligned dataset is empty. Check your data and time columns.")
        sys.exit(1)

    target_col = args.target_col
    if target_col is None:
        # Default to first non-time column in lab data
        lab_cols = [c for c in lab_df.columns if c != lab_time_col]
        if not lab_cols:
            print("Error: No target column found in laboratory data.")
            sys.exit(1)
        target_col = lab_cols[0]

    if target_col not in aligned_df.columns:
        print(f"Error: Target column '{target_col}' not found in aligned data.")
        sys.exit(1)

    print(f"Target column: {target_col}")

    print("Selecting features...")
    time_cols = [lab_time_col, rt_time_col]
    feature_cols = select_features(aligned_df, target_col, time_cols)

    print("Splitting data...")
    data_splits = split_data(aligned_df, target_col, feature_cols, time_col=lab_time_col)

    X_train, y_train = data_splits['train'][0], data_splits['train'][1]
    X_val, y_val = data_splits['val'][0], data_splits['val'][1]
    X_test, y_test = data_splits['test'][0], data_splits['test'][1]

    print(f"Train size: {len(X_train)}, Val size: {len(X_val)}, Test size: {len(X_test)}")

    # Check if there is enough data for sequences
    if len(X_train) < 5 or len(X_val) < 5 or len(X_test) < 5:
        print("Error: Not enough data for sequential splitting. Provide more data.")
        sys.exit(1)

    # Hyperparameter Optimization
    best_lstm = optimize_lstm(X_train, y_train, X_val, y_val)
    best_svr = optimize_svr(X_train, y_train, X_val, y_val)
    best_pls = optimize_pls(X_train, y_train, X_val, y_val)

    # Evaluation on Test Set
    print("\nEvaluating on Test Set...")
    results_df = pd.DataFrame()

    # Add time and true values if available
    test_meta = data_splits['test_meta']
    if test_meta['times'] is not None:
        results_df['Time'] = test_meta['times'].values
    results_df['True_Value'] = y_test

    metrics = []

    for model_name, model in [('LSTM', best_lstm), ('SVR', best_svr), ('PLS', best_pls)]:
        if model is None:
            print(f"Warning: {model_name} model is None. Skipping evaluation.")
            continue

        preds, rmse = evaluate_model(model, X_test, y_test)
        results_df[f'{model_name}_Prediction'] = preds
        metrics.append({'Model': model_name, 'RMSE': rmse})
        print(f"{model_name} Test RMSE: {rmse:.4f}")

    metrics_df = pd.DataFrame(metrics)

    print(f"\nSaving results to {args.output}...")
    with pd.ExcelWriter(args.output) as writer:
        results_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print("Done!")

if __name__ == "__main__":
    main()
