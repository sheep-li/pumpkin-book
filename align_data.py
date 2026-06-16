import argparse
import pandas as pd
import numpy as np
import sys

def detect_time_column(df):
    # 1. Check if any column is already datetime type
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check column names
    time_keywords = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if any(keyword in str(col).lower() for keyword in time_keywords):
            return col

    # 3. Try to parse the first 10 rows of each column to see if it's datetime
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except (ValueError, TypeError):
            continue

    return None

def align_data(lab_file, rt_file, output_file):
    print(f"Reading lab data from {lab_file}...")
    lab_df = pd.read_excel(lab_file)

    print(f"Reading real-time data from {rt_file}...")
    rt_df = pd.read_excel(rt_file)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    if lab_time_col is None:
        raise ValueError("Could not detect time column in lab data.")
    if rt_time_col is None:
        raise ValueError("Could not detect time column in real-time data.")

    print(f"Detected lab time column: {lab_time_col}")
    print(f"Detected real-time time column: {rt_time_col}")

    # Ensure time columns are datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Drop rows with NaT in time columns
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort dataframes by time column (required for merge_asof)
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Record original columns to figure out what came from rt_df after merge
    rt_original_cols = set(rt_df.columns) - {rt_time_col}

    print("Aligning data...")
    # Perform alignment
    # Laboratory data is base (left), RT data is matched to it (right)
    # backward direction: match closest timestamp in RT <= Lab timestamp
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Resolve merged column names for rt_df
    rt_cols_in_merged = []
    for c in rt_original_cols:
        if c in lab_df.columns and c != lab_time_col:
            rt_cols_in_merged.append(c + '_rt')
        else:
            rt_cols_in_merged.append(c)

    # Drop unmatched rows (if all rt variables are NaN after merge)
    if rt_cols_in_merged:
        merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    print(f"Saving aligned data to {output_file}...")
    merged_df.to_excel(output_file, index=False)
    print("Done!")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Align laboratory data and real-time data for soft sensing tasks.")
    parser.add_argument("lab_data", help="Path to laboratory data xlsx file")
    parser.add_argument("rt_data", help="Path to real-time data xlsx file")
    parser.add_argument("-o", "--output", default="aligned_output.xlsx", help="Output aligned file path")

    args = parser.parse_args()
    try:
        align_data(args.lab_data, args.rt_data, args.output)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
