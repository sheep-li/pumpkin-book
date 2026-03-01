import argparse
from align_data import align_data
from modeling import run_modeling_pipeline
import os

def main():
    parser = argparse.ArgumentParser(description="End-to-end soft sensing pipeline: alignment -> modeling -> evaluation")
    parser.add_argument("lab_data_file", help="Path to the low-frequency lab data (.xlsx)")
    parser.add_argument("rt_data_file", help="Path to the high-frequency real-time data (.xlsx)")
    parser.add_argument("target_col", help="The name of the target variable column to predict")
    parser.add_argument("-o", "--output_file", help="Path to output the test predictions (.xlsx)", required=True)
    parser.add_argument("--aligned_file", help="Optional path to save intermediate aligned data (.xlsx)", default=None)

    args = parser.parse_args()

    print("\n==============================")
    print("1. DATA ALIGNMENT STAGE")
    print("==============================")
    aligned_df = align_data(args.lab_data_file, args.rt_data_file, output_path=args.aligned_file)

    print("\n==============================")
    print("2. MODELING STAGE")
    print("==============================")

    # Check if target column exists
    if args.target_col not in aligned_df.columns:
        raise ValueError(f"Target column '{args.target_col}' not found in aligned data columns: {aligned_df.columns.tolist()}")

    run_modeling_pipeline(aligned_df, args.target_col, args.output_file)

if __name__ == "__main__":
    main()
