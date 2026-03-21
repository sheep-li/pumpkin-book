import argparse
import pandas as pd
import sys

def detect_time_column(df, filename):
    """
    Detects the time column in a dataframe by checking for datetime dtypes
    or common header names.
    """
    # 1. Check for datetime dtype
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check for common header names
    common_time_headers = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_time_headers:
            # Try to convert to datetime
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except Exception as e:
                pass

    raise ValueError(f"Could not automatically detect a time column in {filename}. "
                     f"Please ensure the file has a time column with a standard name "
                     f"(e.g., 'time', 'date', '时间', '日期') or is formatted as a datetime.")

def align_data(lab_file, rt_file, output_file, target_col=None):
    try:
        # Load data
        print(f"Loading laboratory data from {lab_file}...")
        df_lab = pd.read_excel(lab_file)
        print(f"Loading real-time data from {rt_file}...")
        df_rt = pd.read_excel(rt_file)
    except Exception as e:
        print(f"Error reading Excel files: {e}")
        sys.exit(1)

    # Detect time columns
    try:
        lab_time_col = detect_time_column(df_lab, lab_file)
        print(f"Detected time column '{lab_time_col}' in laboratory data.")
        rt_time_col = detect_time_column(df_rt, rt_file)
        print(f"Detected time column '{rt_time_col}' in real-time data.")
    except ValueError as e:
        print(e)
        sys.exit(1)

    # Sort dataframes by their respective time columns (required for merge_asof)
    df_lab = df_lab.sort_values(by=lab_time_col).reset_index(drop=True)
    df_rt = df_rt.sort_values(by=rt_time_col).reset_index(drop=True)

    # Rename rt time col to match lab time col for merging if they are different
    if lab_time_col != rt_time_col:
        df_rt = df_rt.rename(columns={rt_time_col: lab_time_col})

    # Perform the alignment
    # Laboratory data is the base (left) because it has sparse target measurements
    print("Aligning data using nearest timestamps...")
    try:
        # We use direction='nearest' to match the closest real-time data point to each lab sample
        merged_df = pd.merge_asof(
            df_lab,
            df_rt,
            on=lab_time_col,
            direction='nearest'
        )
    except Exception as e:
        print(f"Error during alignment (merge_asof): {e}")
        sys.exit(1)

    # Save to output file
    try:
        print(f"Saving aligned data to {output_file}...")
        merged_df.to_excel(output_file, index=False)
        print("Data alignment complete.")
    except Exception as e:
        print(f"Error saving output file: {e}")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing tasks.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data Excel file (sparse target measurements).")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file (frequent process measurements).")
    parser.add_argument("target_col", nargs='?', default=None, help="Optional target column name.")
    parser.add_argument("-o", "--output", dest="output_file", required=True, help="Path to save the aligned output Excel file.")

    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.output_file, args.target_col)

if __name__ == "__main__":
    main()
