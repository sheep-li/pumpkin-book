import argparse
import pandas as pd
import numpy as np
import sys

def detect_time_column(df):
    common_headers = ['time', 'date', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_headers:
            return col

    # Try parsing first 10 rows
    non_numeric_cols = df.select_dtypes(exclude=[np.number]).columns
    for col in non_numeric_cols:
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except (ValueError, TypeError):
            continue
    return None

def main():
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data Excel file (.xlsx)")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file (.xlsx)")
    parser.add_argument("-o", "--output", default="aligned_data.xlsx", help="Path to the output aligned Excel file (.xlsx)")

    args = parser.parse_args()

    try:
        lab_df = pd.read_excel(args.lab_data_file)
        rt_df = pd.read_excel(args.rt_data_file)
    except Exception as e:
        print(f"Error reading Excel files: {e}")
        sys.exit(1)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    if lab_time_col is None:
        print("Could not detect time column in laboratory data.")
        sys.exit(1)
    if rt_time_col is None:
        print("Could not detect time column in real-time data.")
        sys.exit(1)

    print(f"Detected lab time column: {lab_time_col}")
    print(f"Detected real-time time column: {rt_time_col}")

    # Drop NaNs in time columns
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Ensure time columns are datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort dataframes by time
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Align data using merge_asof
    merged_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='backward')

    # Selectively drop rows where no merge match was found (all rt columns are NaN)
    rt_cols_to_check = [col for col in rt_df.columns if col != rt_time_col]
    if rt_cols_to_check:
        merged_df = merged_df.dropna(subset=rt_cols_to_check, how='all').reset_index(drop=True)

    try:
        merged_df.to_excel(args.output, index=False)
        print(f"Aligned data saved to {args.output}")
    except Exception as e:
        print(f"Error saving output file: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
