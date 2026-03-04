import argparse
import pandas as pd
import numpy as np

def find_timestamp_col(df):
    """
    Automatically detects timestamp column by checking for keywords
    ('time', 'timestamp', 'date', 'datetime', '时间') or datetime data types.
    """
    keywords = ['time', 'timestamp', 'date', 'datetime', '时间']

    # First, check by dtype
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Second, check by keywords in column name
    for col in df.columns:
        col_lower = str(col).lower()
        for kw in keywords:
            if kw in col_lower:
                return col

    # If not found, raise an error
    raise ValueError("Could not automatically detect a timestamp column. Please ensure it contains keywords like 'time', 'date', or '时间'.")

def main():
    parser = argparse.ArgumentParser(description="Align lab data with real-time data for soft sensing tasks.")
    parser.add_argument('lab_data_file', help="Path to the low-frequency lab data Excel file.")
    parser.add_argument('rt_data_file', help="Path to the high-frequency real-time data Excel file.")
    parser.add_argument('-o', '--output', dest='output_file', required=True, help="Path for the aligned output Excel file.")

    args = parser.parse_args()

    # Load data
    print(f"Loading lab data from {args.lab_data_file}...")
    lab_df = pd.read_excel(args.lab_data_file)
    print(f"Loading real-time data from {args.rt_data_file}...")
    rt_df = pd.read_excel(args.rt_data_file)

    # Detect timestamp columns
    lab_ts_col = find_timestamp_col(lab_df)
    rt_ts_col = find_timestamp_col(rt_df)
    print(f"Detected lab data timestamp column: {lab_ts_col}")
    print(f"Detected real-time data timestamp column: {rt_ts_col}")

    # Convert to datetime if not already
    lab_df[lab_ts_col] = pd.to_datetime(lab_df[lab_ts_col])
    rt_df[rt_ts_col] = pd.to_datetime(rt_df[rt_ts_col])

    # Rename timestamp columns to a common name for merging if they differ
    common_ts_col = 'timestamp'
    lab_df = lab_df.rename(columns={lab_ts_col: common_ts_col})
    rt_df = rt_df.rename(columns={rt_ts_col: common_ts_col})

    # Sort by timestamp (required by merge_asof)
    lab_df = lab_df.sort_values(common_ts_col).reset_index(drop=True)
    rt_df = rt_df.sort_values(common_ts_col).reset_index(drop=True)

    # Perform alignment using merge_asof with direction='backward'
    # For each row in lab_df, it finds the closest preceding row in rt_df
    # This aligns the high-frequency real-time data to the low-frequency lab data timestamp
    print("Aligning data using backward merge_asof...")
    aligned_df = pd.merge_asof(lab_df, rt_df, on=common_ts_col, direction='backward')

    # Save the aligned data
    print(f"Saving aligned data to {args.output_file}...")
    aligned_df.to_excel(args.output_file, index=False)
    print("Alignment complete.")

if __name__ == '__main__':
    main()
