import argparse
import pandas as pd
import numpy as np
import sys

def detect_time_col(df, filename):
    # 1. Check for datetime64 dtypes
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check for common headers
    common_headers = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        col_str = str(col).lower()
        if any(h in col_str for h in common_headers):
            return col

    # 3. Parse first 10 rows using pd.to_datetime (excluding numeric types)
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            try:
                pd.to_datetime(df[col].head(10))
                return col
            except Exception:
                pass

    raise ValueError(f"Could not automatically detect a time column in {filename}.")

def main():
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing tasks.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data .xlsx file")
    parser.add_argument("rt_data_file", help="Path to the real-time data .xlsx file")
    parser.add_argument("-o", "--output_file", required=True, help="Path to the output .xlsx file")

    args = parser.parse_args()

    try:
        print(f"Reading {args.lab_data_file}...")
        lab_df = pd.read_excel(args.lab_data_file)

        print(f"Reading {args.rt_data_file}...")
        rt_df = pd.read_excel(args.rt_data_file)
    except Exception as e:
        print(f"Error reading input files: {e}")
        sys.exit(1)

    try:
        lab_time_col = detect_time_col(lab_df, args.lab_data_file)
        print(f"Detected time column in lab data: '{lab_time_col}'")

        rt_time_col = detect_time_col(rt_df, args.rt_data_file)
        print(f"Detected time column in real-time data: '{rt_time_col}'")
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

    # Convert to datetime to be sure
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Drop rows with missing time values and sort
    initial_lab_len = len(lab_df)
    lab_df = lab_df.dropna(subset=[lab_time_col])
    if len(lab_df) < initial_lab_len:
        print(f"Dropped {initial_lab_len - len(lab_df)} rows with missing time values from lab data.")
    lab_df = lab_df.sort_values(by=lab_time_col)

    initial_rt_len = len(rt_df)
    rt_df = rt_df.dropna(subset=[rt_time_col])
    if len(rt_df) < initial_rt_len:
        print(f"Dropped {initial_rt_len - len(rt_df)} rows with missing time values from real-time data.")
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Align data using merge_asof
    print("Aligning data...")
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Drop unmatched rows
    # Identify non-time columns from rt_df in the merged dataframe
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]

    # Filter to only columns that actually exist in the merged dataframe (just in case)
    rt_cols_in_merged = [c for c in rt_cols_in_merged if c in merged_df.columns]

    if rt_cols_in_merged:
        initial_merged_len = len(merged_df)
        merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')
        if len(merged_df) < initial_merged_len:
            print(f"Dropped {initial_merged_len - len(merged_df)} rows that could not be matched with real-time data.")

    print(f"Writing aligned data to {args.output_file}...")
    try:
        merged_df.to_excel(args.output_file, index=False)
        print("Done!")
    except Exception as e:
        print(f"Error writing output file: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
