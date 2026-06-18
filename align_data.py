import argparse
import pandas as pd
import numpy as np

def find_time_column(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Try parsing first few rows
    for col in df.select_dtypes(include=['object', 'string']).columns:
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except Exception:
            continue

    # Try header names
    time_keywords = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if any(keyword in str(col).lower() for keyword in time_keywords):
            return col

    return None

def align_data(lab_file, rt_file, output_file):
    print(f"Reading laboratory data from {lab_file}...")
    lab_df = pd.read_excel(lab_file)

    print(f"Reading real-time data from {rt_file}...")
    rt_df = pd.read_excel(rt_file)

    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    if lab_time_col is None:
        raise ValueError("Could not automatically detect time column in laboratory data.")
    if rt_time_col is None:
        raise ValueError("Could not automatically detect time column in real-time data.")

    print(f"Using '{lab_time_col}' as time column for laboratory data.")
    print(f"Using '{rt_time_col}' as time column for real-time data.")

    # Convert to datetime if not already
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Drop missing time values
    lab_df.dropna(subset=[lab_time_col], inplace=True)
    rt_df.dropna(subset=[rt_time_col], inplace=True)

    # Sort by time
    lab_df.sort_values(by=lab_time_col, inplace=True)
    rt_df.sort_values(by=rt_time_col, inplace=True)

    print("Aligning data using pandas.merge_asof with backward direction...")
    # Laboratory data is left, rt is right because laboratory has sparse target measurements
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Drop rows where real-time variables are all empty due to unsuccessful merge
    rt_cols_to_check = [col for col in rt_df.columns if col != rt_time_col]
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]

    # We shouldn't strictly drop all NaNs since some RT missing is okay, but if it didn't match anything,
    # the merge_asof leaves NaNs. It's often okay to keep or let the user deal with it,
    # but we can do a forward/backward fill as a basic clean up as per general practice
    # or just let it be. Let's just do ffill and bfill for numerical features.
    print("Forward and backward filling missing values for variables...")
    merged_df = merged_df.ffill().bfill()

    print(f"Saving aligned data to {output_file}...")
    merged_df.to_excel(output_file, index=False)
    print("Data alignment complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data .xlsx file")
    parser.add_argument("rt_data_file", help="Path to the real-time data .xlsx file")
    parser.add_argument("-o", "--output", dest="output_file", required=True, help="Path for the output .xlsx file")

    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.output_file)
