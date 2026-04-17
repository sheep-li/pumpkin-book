import argparse
from soft_sensing.data_processor import load_and_align_data, feature_selection
from soft_sensing.pipeline import evaluate_pipeline

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Pipeline")
    parser.add_argument("lab_data_file", help="Path to the laboratory data Excel file")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file")
    parser.add_argument("-o", "--output_file", required=True, help="Path to output Excel file")
    parser.add_argument("-t", "--target_col", required=True, help="Name of the target column in laboratory data")

    args = parser.parse_args()

    print(f"Loading and aligning data from {args.lab_data_file} and {args.rt_data_file}...")
    merged_df, time_col = load_and_align_data(args.lab_data_file, args.rt_data_file)
    print(f"Aligned data shape: {merged_df.shape}")

    print(f"Selecting features based on correlation with '{args.target_col}'...")
    selected_features = feature_selection(merged_df, args.target_col, time_col)
    print(f"Selected {len(selected_features)} features: {selected_features}")

    print("Evaluating models (SVR, PLS, LSTM)...")
    evaluate_pipeline(merged_df, selected_features, args.target_col, args.output_file)
    print(f"Pipeline evaluation complete. Results saved to {args.output_file}")

if __name__ == "__main__":
    main()
