import argparse
import pandas as pd
import numpy as np

def detect_time_column(df):
    """
    Automatically detect the time column in a DataFrame.
    """
    # 1. Check for datetime64 dtype
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check for common headers
    common_headers = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if any(header in str(col).lower() for header in common_headers):
            return col

    # 3. Parse first 10 rows using pd.to_datetime (excluding numeric column types beforehand)
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except Exception:
            continue

    raise ValueError("Could not automatically detect the time column. Please ensure one exists.")

def align_data(lab_file, rt_file, output_file):
    # Load data
    print(f"Loading laboratory data from {lab_file}...")
    lab_df = pd.read_excel(lab_file)
    print(f"Loading real-time data from {rt_file}...")
    rt_df = pd.read_excel(rt_file)

    # Detect time columns
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    print(f"Detected laboratory time column: '{lab_time_col}'")
    print(f"Detected real-time time column: '{rt_time_col}'")

    # Ensure time columns are datetime objects
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Drop NaT in time columns
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort by time column
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Align data using merge_asof
    # left_on is lab_time_col, right_on is rt_time_col
    print("Aligning data...")
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Resolve post-merge column names for rt_df to check for unmatched rows
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]

    # Drop unmatched rows (where all real-time columns are missing after alignment)
    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    # Apply ffill and bfill for missing values
    merged_df = merged_df.ffill().bfill()

    # Save to new Excel file
    print(f"Saving aligned data to {output_file}...")
    merged_df.to_excel(output_file, index=False)
    print("Data alignment complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing tasks.")
    parser.add_argument("lab_file", help="Path to the laboratory data .xlsx file (base).")
    parser.add_argument("rt_file", help="Path to the real-time data .xlsx file.")
    parser.add_argument("-o", "--output", default="aligned_data.xlsx", help="Path for the output .xlsx file.")

    args = parser.parse_args()

    align_data(args.lab_file, args.rt_file, args.output)
