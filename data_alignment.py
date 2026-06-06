import argparse
import pandas as pd
import numpy as np

def detect_time_column(df):
    # 1. Check if there's already a datetime column
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check common names
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if any(name in str(col).lower() for name in common_names):
            try:
                # Try parsing to make sure it's valid datetime
                pd.to_datetime(df[col].dropna().head(10))
                return col
            except Exception:
                pass

    # 3. Try to parse first 10 rows for non-numeric columns
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            try:
                pd.to_datetime(df[col].dropna().head(10))
                return col
            except Exception:
                pass

    raise ValueError("Cannot detect time column in the dataset.")

def align_data(lab_file, rt_file, output_file):
    print(f"Reading lab data from {lab_file}...")
    lab_df = pd.read_excel(lab_file)
    print(f"Reading real-time data from {rt_file}...")
    rt_df = pd.read_excel(rt_file)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    print(f"Detected lab time column: {lab_time_col}")
    print(f"Detected real-time time column: {rt_time_col}")

    # Convert to datetime and drop NaT
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort by time column
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Merge using merge_asof with backward direction
    print("Aligning data using backward merge_asof...")
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Determine real-time columns in the merged dataframe to drop rows that didn't match anything
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]

    # If there are real-time columns, we can optionally drop rows where all real-time data is missing
    if rt_cols_in_merged:
        merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    print(f"Saving aligned data to {output_file}...")
    merged_df.to_excel(output_file, index=False)
    print("Done!")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing tasks.")
    parser.add_argument('lab_data_file', help="Path to the laboratory data Excel file (.xlsx)")
    parser.add_argument('rt_data_file', help="Path to the real-time data Excel file (.xlsx)")
    parser.add_argument('-o', '--output', dest='output_file', required=True, help="Path to save the aligned output Excel file (.xlsx)")

    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.output_file)
