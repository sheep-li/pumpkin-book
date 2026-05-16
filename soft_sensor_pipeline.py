import pandas as pd
import numpy as np
import argparse
import sys
import os

def detect_time_column(df):
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    # Check for common names
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # Parse first 10 rows to see if any column is datetime
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue # explicitly exclude numeric types to prevent parsing ints
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except Exception:
            pass
    return None

def align_data(lab_file, rt_file, output_file):
    print(f"Reading lab file: {lab_file}")
    try:
        lab_df = pd.read_excel(lab_file)
    except Exception as e:
        print(f"Error reading {lab_file}: {e}")
        sys.exit(1)

    print(f"Reading real-time file: {rt_file}")
    try:
        rt_df = pd.read_excel(rt_file)
    except Exception as e:
        print(f"Error reading {rt_file}: {e}")
        sys.exit(1)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    if lab_time_col is None:
        print("Could not automatically detect time column in lab data.")
        sys.exit(1)
    if rt_time_col is None:
        print("Could not automatically detect time column in real-time data.")
        sys.exit(1)

    print(f"Detected lab time column: {lab_time_col}")
    print(f"Detected real-time time column: {rt_time_col}")

    # Convert to datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Explicitly drop NaT before merge
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    print("Aligning data using pandas.merge_asof with backward direction...")
    # Base is lab data (left)
    aligned_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Dynamic drop if unmatched
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]
    if len(rt_cols_to_check) > 0:
        # Check if identical name caused merge without suffix
        cols_in_aligned = []
        for c in rt_cols_to_check:
            if c + '_rt' in aligned_df.columns:
                cols_in_aligned.append(c + '_rt')
            elif c in aligned_df.columns and c != lab_time_col:
                cols_in_aligned.append(c)
        if cols_in_aligned:
            aligned_df = aligned_df.dropna(subset=cols_in_aligned, how='all')

    print(f"Saving aligned data to {output_file}")
    try:
        aligned_df.to_excel(output_file, index=False)
        print("Done.")
    except Exception as e:
        print(f"Error saving to {output_file}: {e}")
        sys.exit(1)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing.")
    parser.add_argument('lab_file', type=str, help="Path to the laboratory data .xlsx file")
    parser.add_argument('rt_file', type=str, help="Path to the real-time data .xlsx file")
    parser.add_argument('-o', '--output', type=str, default='aligned_data.xlsx', help="Output .xlsx file path")

    args = parser.parse_args()

    align_data(args.lab_file, args.rt_file, args.output)
