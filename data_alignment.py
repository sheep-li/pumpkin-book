import argparse
import pandas as pd
import numpy as np

def find_time_column(df):
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    # Check by name first (case-insensitive)
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # Try parsing first 10 rows
    for col in df.columns:
        # Exclude purely numeric types to prevent simple integers being parsed as 1970-01-01
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except Exception:
            pass
    raise ValueError("Could not automatically find a time column.")

def align_data(lab_file, rt_file, output_file):
    print(f"Loading laboratory data from {lab_file}...")
    lab_df = pd.read_excel(lab_file)
    lab_time_col = find_time_column(lab_df)
    print(f"Detected time column for laboratory data: {lab_time_col}")

    print(f"Loading real-time data from {rt_file}...")
    rt_df = pd.read_excel(rt_file)
    rt_time_col = find_time_column(rt_df)
    print(f"Detected time column for real-time data: {rt_time_col}")

    # Process time columns
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(rt_time_col)

    print("Aligning data using pandas.merge_asof with direction='backward'...")
    # Use merge_asof: left is lab (base), right is rt (more frequent)
    # Match the last valid real-time point before or exactly at the lab timestamp
    merged_df = pd.merge_asof(
        lab_df, rt_df,
        left_on=lab_time_col, right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Figure out the names of the real-time columns in the merged dataframe
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]

    # Drop rows where NO real-time data matched (all real-time columns are NA)
    # This might happen if the lab timestamp is before any available real-time data
    if rt_cols_in_merged:
        merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    print(f"Saving aligned data to {output_file}...")
    merged_df.to_excel(output_file, index=False)
    print("Done!")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data .xlsx file")
    parser.add_argument("rt_data_file", help="Path to the real-time data .xlsx file")
    parser.add_argument("-o", "--output", default="aligned_data.xlsx", help="Path for the output .xlsx file")

    args = parser.parse_args()

    try:
        align_data(args.lab_data_file, args.rt_data_file, args.output)
    except Exception as e:
        print(f"Error: {e}")
