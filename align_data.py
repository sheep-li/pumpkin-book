import argparse
import pandas as pd
import numpy as np
import sys

def detect_time_column(df):
    # 1. Check if any column is already datetime64
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check common header names
    common_headers = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if any(h in str(col).lower() for h in common_headers):
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except Exception:
                pass

    # 3. Parse first 10 rows
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            df[col] = pd.to_datetime(df[col])
            return col
        except Exception:
            pass

    return None

def align_data(lab_file, rt_file, output_file):
    print(f"Reading lab data from {lab_file}...")
    lab_df = pd.read_excel(lab_file)
    print(f"Reading RT data from {rt_file}...")
    rt_df = pd.read_excel(rt_file)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    if not lab_time_col:
        print("Error: Could not detect time column in lab data.")
        sys.exit(1)
    if not rt_time_col:
        print("Error: Could not detect time column in RT data.")
        sys.exit(1)

    print(f"Detected lab time column: {lab_time_col}")
    print(f"Detected RT time column: {rt_time_col}")

    # Convert to datetime explicitly if not already
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Drop rows with missing time values
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort by time column
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Align data using merge_asof
    # Note: merge_asof requires the left_on and right_on columns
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
    # Real-time data columns in the merged dataframe:
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]

    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    print(f"Saving aligned data to {output_file}...")
    merged_df.to_excel(output_file, index=False)
    print("Data alignment complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data.")
    parser.add_argument("lab_data", help="Path to the laboratory data .xlsx file")
    parser.add_argument("rt_data", help="Path to the real-time data .xlsx file")
    parser.add_argument("-o", "--output", help="Path to the output .xlsx file", required=True)

    args = parser.parse_args()

    align_data(args.lab_data, args.rt_data, args.output)
