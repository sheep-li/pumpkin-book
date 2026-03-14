import argparse
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error

from soft_sensing.data import align_data, select_variables, split_data
from soft_sensing.models import SVRWrapper, PLSWrapper, LSTMWrapper

def main():
    parser = argparse.ArgumentParser(description='Soft Sensing Pipeline for Data Alignment, Feature Selection, and Modeling')
    parser.add_argument('lab_data_file', type=str, help='Path to the laboratory data Excel file')
    parser.add_argument('rt_data_file', type=str, help='Path to the real-time data Excel file')
    parser.add_argument('target_col', type=str, nargs='?', default=None, help='Target variable column name. If not provided, the first non-time column in lab data will be used.')
    parser.add_argument('-o', '--output', type=str, required=True, help='Path to save the output test results Excel file')

    args = parser.parse_args()

    print("Loading data...")
    lab_df = pd.read_excel(args.lab_data_file)
    rt_df = pd.read_excel(args.rt_data_file)

    print("Aligning data...")
    aligned_df, lab_time_col = align_data(lab_df, rt_df)

    target_col = args.target_col
    if target_col is None:
        # Default to first non-time column in lab_df
        for col in lab_df.columns:
            if col != lab_time_col and pd.api.types.is_numeric_dtype(lab_df[col]):
                target_col = col
                break
        if target_col is None:
            raise ValueError("Could not automatically detect a numeric target column in laboratory data.")

    print(f"Target column: {target_col}")

    print("Selecting features based on correlation...")
    # Drop rows where target is missing before correlation
    clean_df = aligned_df.dropna(subset=[target_col])
    selected_features = select_variables(clean_df, target_col, threshold=0.1)

    if not selected_features:
        raise ValueError("No features selected. All correlations are below the threshold.")

    print(f"Selected {len(selected_features)} features.")

    print("Splitting data into train/val/test...")
    (X_train, y_train), (X_val, y_val), (X_test, y_test), test_df = split_data(aligned_df, target_col, selected_features)

    print(f"Train size: {len(X_train)}, Val size: {len(X_val)}, Test size: {len(X_test)}")

    results_df = test_df.copy()

    models = {
        'SVR': SVRWrapper(),
        'PLS': PLSWrapper(),
        'LSTM': LSTMWrapper()
    }

    metrics = []

    for name, model in models.items():
        print(f"\nTraining and tuning {name}...")
        model.fit(X_train, y_train, X_val, y_val)

        print(f"Evaluating {name} on test set...")
        preds = model.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, preds))
        metrics.append({'Model': name, 'RMSE': rmse})
        print(f"{name} Test RMSE: {rmse:.4f}")

        results_df[f'{name}_Predict'] = preds

    print(f"\nSaving results to {args.output}...")
    with pd.ExcelWriter(args.output) as writer:
        results_df.to_excel(writer, sheet_name='Test Predictions', index=False)
        metrics_df = pd.DataFrame(metrics)
        metrics_df.to_excel(writer, sheet_name='Test Metrics', index=False)

    print("Pipeline completed successfully.")

if __name__ == "__main__":
    main()
