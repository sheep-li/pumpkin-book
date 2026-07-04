import argparse
import pandas as pd
import numpy as np

def detect_time_column(df):
    """
    Automatically detect the time column in a dataframe.
    Checks dtypes, common names, and attempts parsing the first 10 rows.
    """
    # 1. Check if there's already a datetime column
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check by common names
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if any(name in str(col).lower() for name in common_names):
            # Try to convert it
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except Exception:
                pass

    # 3. Try parsing the first 10 rows for non-numeric columns
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue

        try:
            sample = df[col].dropna().head(10)
            if len(sample) == 0:
                continue
            pd.to_datetime(sample)
            # If successful, convert the whole column
            df[col] = pd.to_datetime(df[col])
            return col
        except Exception:
            pass

    raise ValueError("Could not automatically detect a time column.")

def align_data(lab_file, rt_file, output_file):
    print(f"Loading lab data from {lab_file}...")
    lab_df = pd.read_excel(lab_file)
    print(f"Loading real-time data from {rt_file}...")
    rt_df = pd.read_excel(rt_file)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    print(f"Detected lab time column: {lab_time_col}")
    print(f"Detected real-time time column: {rt_time_col}")

    # Drop rows with NaT in time columns
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort dataframes by their time columns to prevent ValueErrors during merge_asof
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    print("Aligning data using backward merge_asof...")
    # Lab data is the base (left) dataframe because it contains sparse target measurements.
    # We use direction='backward' to find the most recent real-time data before the lab timestamp.
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Find real-time columns in the merged dataframe to drop rows with entirely missing real-time data
    rt_cols_to_check = [col for col in rt_df.columns if col != rt_time_col]

    # Resolve post-merge column names (accounting for suffixes if there were overlaps)
    rt_cols_in_merged = [
        c + '_rt' if c in lab_df.columns and c != lab_time_col else c
        for c in rt_cols_to_check
    ]

    # Drop rows where ALL real-time data columns are missing (e.g. if a chunk was dropped)
    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    print(f"Saving aligned data to {output_file}...")
    merged_df.to_excel(output_file, index=False)
    print("Done!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data Excel file")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file")
    parser.add_argument("-o", "--output", default="aligned_data.xlsx", help="Path to the output Excel file (default: aligned_data.xlsx)")

    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.output)
