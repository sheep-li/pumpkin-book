import argparse
from soft_sensing.data_processor import align_data, split_data, select_features
from soft_sensing.models import run_models, save_results

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Pipeline CLI")
    parser.add_argument("lab_data_file", help="Path to the laboratory data Excel file")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file")
    parser.add_argument("-o", "--output", required=True, help="Path for the output results Excel file")
    parser.add_argument("-t", "--target", required=True, help="Name of the target column in the data")

    args = parser.parse_args()

    print(f"Aligning data from {args.lab_data_file} and {args.rt_data_file}...")
    merged_df, time_col = align_data(args.lab_data_file, args.rt_data_file)
    print(f"Data aligned. Shape: {merged_df.shape}")

    print(f"Splitting data based on target column '{args.target}'...")
    train_df, val_df, test_df = split_data(merged_df, args.target)

    print("Selecting features based on Pearson correlation...")
    features = select_features(train_df, args.target, time_col, threshold=0.1)
    print(f"Selected {len(features)} features: {features}")

    print("Running models (SVR, PLS, LSTM) and performing hyperparameter tuning...")
    results, test_predictions = run_models(train_df, val_df, test_df, features, args.target)

    print(f"Test RMSE Results: {results}")

    print(f"Saving results to {args.output}...")
    save_results(test_predictions, results, args.output)
    print("Done!")

if __name__ == "__main__":
    main()
