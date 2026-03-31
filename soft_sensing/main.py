import argparse
import pandas as pd
import numpy as np
import sys

def find_time_column(df):
    # Check if any column is already a datetime type
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check for common time column names (case-insensitive)
    common_names = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # Try converting columns to datetime and see if any succeeds with a high rate
    for col in df.columns:
        try:
            # We don't want to convert numeric-only columns to datetime carelessly
            # Only string or object columns are good candidates if not already detected
            if df[col].dtype == 'object' or df[col].dtype == 'string':
                converted = pd.to_datetime(df[col], errors='coerce')
                # If a significant portion is successfully converted to datetime
                if converted.notna().sum() / len(df) > 0.8:
                    return col
        except Exception:
            pass

    return None

def align_data(lab_file, rt_file, output_file):
    print(f"Loading laboratory data from {lab_file}...")
    df_lab = pd.read_excel(lab_file)

    print(f"Loading real-time data from {rt_file}...")
    df_rt = pd.read_excel(rt_file)

    lab_time_col = find_time_column(df_lab)
    if lab_time_col is None:
        print("Error: Could not automatically detect time column in laboratory data.")
        sys.exit(1)
    print(f"Detected laboratory time column: {lab_time_col}")

    rt_time_col = find_time_column(df_rt)
    if rt_time_col is None:
        print("Error: Could not automatically detect time column in real-time data.")
        sys.exit(1)
    print(f"Detected real-time time column: {rt_time_col}")

    # Convert time columns to datetime
    df_lab[lab_time_col] = pd.to_datetime(df_lab[lab_time_col])
    df_rt[rt_time_col] = pd.to_datetime(df_rt[rt_time_col])

    # Sort by time columns (required for merge_asof)
    df_lab = df_lab.sort_values(by=lab_time_col).reset_index(drop=True)
    df_rt = df_rt.sort_values(by=rt_time_col).reset_index(drop=True)

    print("Aligning real-time data to laboratory data timestamps...")
    aligned_df = pd.merge_asof(
        df_lab,
        df_rt,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='nearest'
    )

    print(f"Saving aligned data to {output_file}...")
    aligned_df.to_excel(output_file, index=False)
    print("Alignment complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data for soft sensing tasks.")
    parser.add_argument("lab_file", help="Path to the laboratory data Excel file (.xlsx)")
    parser.add_argument("rt_file", help="Path to the real-time data Excel file (.xlsx)")
    parser.add_argument("-o", "--output", dest="output", default="aligned_data.xlsx", help="Path to the output Excel file (.xlsx) (default: aligned_data.xlsx)")

    args = parser.parse_args()

    align_data(args.lab_file, args.rt_file, args.output)
