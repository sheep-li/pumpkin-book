import argparse
import pandas as pd
import numpy as np

def detect_time_column(df):
    keywords = ['time', 'date', 'timestamp', '时间', '日期']

    # 1. Check existing datetime dtypes
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check keywords in column names
    for col in df.columns:
        if any(kw in str(col).lower() for kw in keywords):
            # Try parsing to confirm it can be a datetime
            try:
                pd.to_datetime(df[col].dropna().head(10))
                return col
            except (ValueError, TypeError):
                continue

    # 3. Try parsing string/object columns
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            try:
                pd.to_datetime(df[col].dropna().head(10))
                return col
            except (ValueError, TypeError):
                continue

    raise ValueError("Could not automatically detect a time column.")

def main():
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing tasks.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data .xlsx file")
    parser.add_argument("rt_data_file", help="Path to the real-time data .xlsx file")
    parser.add_argument("-o", "--output", dest="output_file", required=True, help="Path to save the aligned .xlsx output file")

    args = parser.parse_args()

    print(f"Loading laboratory data from {args.lab_data_file}...")
    lab_df = pd.read_excel(args.lab_data_file)

    print(f"Loading real-time data from {args.rt_data_file}...")
    rt_df = pd.read_excel(args.rt_data_file)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    print(f"Detected laboratory time column: '{lab_time_col}'")
    print(f"Detected real-time time column: '{rt_time_col}'")

    # Convert to datetime and drop NaT
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort by time
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    print("Aligning data...")
    # Get columns from real-time df to track unmatched rows
    rt_cols_to_check = [col for col in rt_df.columns if col != rt_time_col]

    # Perform alignment
    merged_df = pd.merge_asof(
        left=lab_df,
        right=rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Drop rows where no real-time data was matched
    # Resolve post-merge column names for real-time data
    rt_cols_in_merged = [
        c + '_rt' if c in lab_df.columns and c != lab_time_col else c
        for c in rt_cols_to_check
    ]

    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    print(f"Saving aligned data to {args.output_file}...")
    merged_df.to_excel(args.output_file, index=False)
    print("Done!")

if __name__ == "__main__":
    main()
