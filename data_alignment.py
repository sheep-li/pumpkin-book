import argparse
import pandas as pd
import numpy as np
import sys

def detect_time_column(df):
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    # 1. Try common names
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # 2. Try parsing first 10 rows
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except Exception:
            continue

    raise ValueError("Could not automatically detect time column.")

def align_data(lab_path, rt_path, output_path):
    print(f"Loading lab data from {lab_path}...")
    lab_df = pd.read_excel(lab_path)

    print(f"Loading real-time data from {rt_path}...")
    rt_df = pd.read_excel(rt_path)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    print(f"Detected time column in lab data: {lab_time_col}")
    print(f"Detected time column in real-time data: {rt_time_col}")

    # Convert to datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Drop NaT
    lab_df.dropna(subset=[lab_time_col], inplace=True)
    rt_df.dropna(subset=[rt_time_col], inplace=True)

    # Sort by time column
    lab_df.sort_values(by=lab_time_col, inplace=True)
    rt_df.sort_values(by=rt_time_col, inplace=True)

    # Perform merge_asof
    print("Aligning data using backward fill...")
    aligned_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Dynamically drop unmatched rows
    rt_cols = [c for c in rt_df.columns if c != rt_time_col]
    rt_cols_to_check = []
    for c in rt_cols:
        if c in lab_df.columns and c != lab_time_col:
            rt_cols_to_check.append(c + '_rt')
        else:
            rt_cols_to_check.append(c)

    # if lab_time_col and rt_time_col are identical, merge_asof will unify them.

    if len(rt_cols_to_check) > 0:
        # Check if these columns exist in aligned_df
        valid_cols_to_check = [c for c in rt_cols_to_check if c in aligned_df.columns]
        if len(valid_cols_to_check) > 0:
            aligned_df.dropna(subset=valid_cols_to_check, how='all', inplace=True)

    print(f"Saving aligned data to {output_path}...")
    aligned_df.to_excel(output_path, index=False)
    print("Done!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data for soft sensing.")
    parser.add_argument("lab_data", help="Path to the laboratory data .xlsx file")
    parser.add_argument("rt_data", help="Path to the real-time data .xlsx file")
    parser.add_argument("-o", "--output", default="aligned_data.xlsx", help="Path to the output .xlsx file")

    args = parser.parse_args()

    try:
        align_data(args.lab_data, args.rt_data, args.output)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
