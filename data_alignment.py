import argparse
import pandas as pd
import numpy as np

def find_time_column(df):
    common_headers = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in common_headers:
            return col

    # Try parsing the first 10 rows
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except (ValueError, TypeError):
            continue

    raise ValueError("Could not automatically detect a time column.")

def align_data(lab_file, rt_file, output_file):
    print(f"Loading lab data from {lab_file}...")
    lab_df = pd.read_excel(lab_file)
    print(f"Loading real-time data from {rt_file}...")
    rt_df = pd.read_excel(rt_file)

    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    print(f"Lab data time column: {lab_time_col}")
    print(f"Real-time data time column: {rt_time_col}")

    # Convert to datetime and coerce errors to NaT
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col], errors='coerce')
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col], errors='coerce')

    # Drop rows with missing time values
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort dataframes by time column
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Perform merge_asof
    # Laboratory data is the base (left)
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Dynamically drop unmatched rows
    rt_cols = [col for col in rt_df.columns if col != rt_time_col]
    rt_cols_to_check = []
    for col in rt_cols:
        if col in lab_df.columns:
            rt_cols_to_check.append(f"{col}_rt")
        else:
            rt_cols_to_check.append(col)

    # Handle cases where identical time column names cause merge_asof to unify them without a suffix
    rt_cols_to_check = [col for col in rt_cols_to_check if col in merged_df.columns]

    if len(rt_cols_to_check) > 0:
        merged_df = merged_df.dropna(subset=rt_cols_to_check, how='all')

    print(f"Saving aligned data to {output_file}...")
    merged_df.to_excel(output_file, index=False)
    print("Done!")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data Excel file (.xlsx)")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file (.xlsx)")
    parser.add_argument("-o", "--output", dest="output_file", default="aligned_data.xlsx", help="Path to the output Excel file (.xlsx)")

    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.output_file)
