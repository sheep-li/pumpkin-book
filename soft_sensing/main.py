import argparse
from soft_sensing.data_processor import align_data
from soft_sensing.pipeline import run_pipeline

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Pipeline")
    parser.add_argument("lab_data_file", help="Path to laboratory data Excel file")
    parser.add_argument("rt_data_file", help="Path to real-time data Excel file")
    parser.add_argument("-o", "--output", default="output.xlsx", help="Path to output Excel file")

    args = parser.parse_args()

    print("Aligning data...")
    merged_df, time_col = align_data(args.lab_data_file, args.rt_data_file)

    # Assuming target column is the first numeric column from lab data (excluding time)
    # Since we merge_asof backward, lab columns keep their names, and we can find the target.
    # We will pick the first numeric column in merged_df that came from lab_df.
    # For simplicity, we can just pick the first numeric column that is not the time column.
    import numpy as np
    numeric_cols = merged_df.select_dtypes(include=[np.number]).columns
    target_col = None
    for col in numeric_cols:
        if col != time_col:
            target_col = col
            break

    if not target_col:
        raise ValueError("Could not automatically determine target column.")

    print(f"Target column detected: {target_col}")

    print("Running pipeline...")
    results, metrics = run_pipeline(merged_df, time_col, target_col, args.output)

    print(f"Results saved to {args.output}")
    print("Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

if __name__ == "__main__":
    main()
