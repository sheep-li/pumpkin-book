import argparse
import pandas as pd
import numpy as np
import sys

def detect_time_column(df):
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    # Check common names first
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # Try parsing first 10 rows
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except Exception:
            pass

    raise ValueError("Could not automatically detect time column.")

def align_data(lab_file, rt_file, output_file):
    print(f"Loading laboratory data from {lab_file}...")
    lab_df = pd.read_excel(lab_file)
    print(f"Loading real-time data from {rt_file}...")
    rt_df = pd.read_excel(rt_file)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    print(f"Detected lab time column: {lab_time_col}")
    print(f"Detected real-time time column: {rt_time_col}")

    # Convert to datetime and drop NaT
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(by=lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(by=rt_time_col)

    # Identify right columns that will be checked for NaN after merge
    # excluding the right time column (since it may be merged or dropped)
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]

    # We must construct the right column names after merge to drop unmatched rows.
    # If the time column names are different, merge_asof will keep both, but if they are the same,
    # merge_asof uses `on` and merges them into one. We are using left_on and right_on here, so they will be distinct,
    # except if the names are identical, in which case both will be present. Wait, pandas merge_asof with left_on and right_on
    # keeps both columns.

    # To handle suffixes and column tracking:
    # If a column exists in both, it gets a suffix.
    merged_rt_cols = []
    for c in rt_cols_to_check:
        if c in lab_df.columns:
            merged_rt_cols.append(f"{c}_rt")
        else:
            merged_rt_cols.append(c)

    print("Aligning data using backward merge...")
    merged_df = pd.merge_asof(
        lab_df, rt_df,
        left_on=lab_time_col, right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    if len(merged_rt_cols) > 0:
        # Drop rows where ALL real-time values are NaN
        merged_df = merged_df.dropna(subset=merged_rt_cols, how='all')

    print(f"Saving aligned data to {output_file}...")
    merged_df.to_excel(output_file, index=False)
    print("Done!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data for soft sensing.")
    parser.add_argument("lab_file", help="Path to laboratory data file (.xlsx)")
    parser.add_argument("rt_file", help="Path to real-time data file (.xlsx)")
    parser.add_argument("-o", "--output", required=True, help="Path to output file (.xlsx)")

    args = parser.parse_args()

    try:
        align_data(args.lab_file, args.rt_file, args.output)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
