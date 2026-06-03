import argparse
import pandas as pd
import numpy as np

def detect_time_col(df):
    common_time_headers = ['time', 'date', 'timestamp', '时间', '日期']
    # 1. Check for common headers
    for col in df.columns:
        if str(col).lower() in common_time_headers:
            return col

    # 2. Try to parse first 10 rows
    for col in df.columns:
        # Exclude numeric column types to prevent incorrectly parsing simple integers
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except Exception:
            continue

    raise ValueError("Could not automatically detect time column.")

def align_data(lab_path, rt_path, output_path):
    print(f"Reading lab data from {lab_path}")
    lab_df = pd.read_excel(lab_path)
    print(f"Reading real-time data from {rt_path}")
    rt_df = pd.read_excel(rt_path)

    lab_time_col = detect_time_col(lab_df)
    rt_time_col = detect_time_col(rt_df)

    print(f"Detected lab time column: {lab_time_col}")
    print(f"Detected real-time time column: {rt_time_col}")

    # Ensure they are datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Drop NaT
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # To avoid KeyErrors when dropping empty merged rows, we can check overlapping columns
    # and properly resolve post-merge names, as pandas applies suffixes.
    # We will just drop columns that are empty.

    print("Aligning data...")
    # pandas.merge_asof backward
    aligned_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Identify real-time columns in the merged dataframe to check if matched
    rt_cols_to_check = rt_df.columns
    rt_cols_in_merged = [
        c + '_rt' if c in lab_df.columns and c != lab_time_col else c
        for c in rt_cols_to_check
    ]
    # Filter only columns that actually exist in the merged dataframe (excluding right_on time column which might be dropped/kept depending on version)
    rt_cols_in_merged = [c for c in rt_cols_in_merged if c in aligned_df.columns and c != rt_time_col]

    if rt_cols_in_merged:
        # Drop rows where all real-time columns are NaN
        aligned_df = aligned_df.dropna(subset=rt_cols_in_merged, how='all')

    print(f"Saving aligned data to {output_path}")
    aligned_df.to_excel(output_path, index=False)
    print("Alignment complete.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Data alignment for soft sensing tasks")
    parser.add_argument('lab_data', help="Path to laboratory data Excel file")
    parser.add_argument('rt_data', help="Path to real-time data Excel file")
    parser.add_argument('-o', '--output', help="Path to output Excel file", required=True)

    args = parser.parse_args()

    align_data(args.lab_data, args.rt_data, args.output)
