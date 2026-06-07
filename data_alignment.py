import argparse
import pandas as pd
import numpy as np
import sys
import warnings

warnings.filterwarnings('ignore', category=UserWarning, module='openpyxl')

def detect_time_column(df, fallback_rows=10):
    # 1. Check for common time column names
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if any(name in str(col).lower() for name in common_names):
            return col

    # 2. Check for datetime dtype
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 3. Fallback parsing of first few rows
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(fallback_rows))
            return col
        except (ValueError, TypeError):
            continue

    return None

def align_data(lab_file, rt_file, output_file):
    print(f"Reading laboratory data from {lab_file}...")
    try:
        lab_df = pd.read_excel(lab_file)
    except Exception as e:
        print(f"Error reading {lab_file}: {e}")
        sys.exit(1)

    print(f"Reading real-time data from {rt_file}...")
    try:
        rt_df = pd.read_excel(rt_file)
    except Exception as e:
        print(f"Error reading {rt_file}: {e}")
        sys.exit(1)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    if not lab_time_col:
        print("Could not detect time column in laboratory data.")
        sys.exit(1)
    if not rt_time_col:
        print("Could not detect time column in real-time data.")
        sys.exit(1)

    print(f"Detected lab time column: '{lab_time_col}'")
    print(f"Detected real-time time column: '{rt_time_col}'")

    # Convert to datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Drop rows with missing time
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort by time
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Identify real-time columns to check for all-NA after merge
    rt_cols_to_check = [col for col in rt_df.columns if col != rt_time_col]

    print("Aligning data using merge_asof...")
    # Perform merge_asof
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Resolve post-merge column names for real-time columns
    rt_cols_in_merged = [
        col + '_rt' if col in lab_df.columns and col != lab_time_col else col
        for col in rt_cols_to_check
    ]

    # Keep only resolved columns that actually exist in the merged dataframe
    rt_cols_in_merged = [col for col in rt_cols_in_merged if col in merged_df.columns]

    # Drop rows where ALL real-time features are missing (i.e. no match found within constraints if tolerance was used, or just missing data)
    if rt_cols_in_merged:
        merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    print(f"Alignment complete. Resulting shape: {merged_df.shape}")
    print(f"Saving to {output_file}...")
    try:
        merged_df.to_excel(output_file, index=False)
        print("Successfully saved aligned data.")
    except Exception as e:
        print(f"Error saving output to {output_file}: {e}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data Excel file (.xlsx)")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file (.xlsx)")
    parser.add_argument("-o", "--output", required=True, help="Path for the output aligned Excel file (.xlsx)")

    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.output)

if __name__ == "__main__":
    main()
