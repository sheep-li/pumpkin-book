import pandas as pd
import numpy as np
import argparse
import sys

def detect_time_column(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check by name
    lower_cols = [str(c).lower() for c in df.columns]
    for i, col in enumerate(lower_cols):
        for keyword in ['time', 'date', 'timestamp', '时间', '日期']:
            if keyword in col:
                return df.columns[i]

    # Check by parsing
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            try:
                pd.to_datetime(df[col].head(10))
                return col
            except Exception:
                pass
    return None

def align_data(lab_file, rt_file, output_file):
    print(f"Reading lab data from {lab_file}...")
    lab_df = pd.read_excel(lab_file)
    print(f"Reading real-time data from {rt_file}...")
    rt_df = pd.read_excel(rt_file)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    if not lab_time_col:
        print("Could not detect time column in lab data.")
        sys.exit(1)
    if not rt_time_col:
        print("Could not detect time column in real-time data.")
        sys.exit(1)

    print(f"Lab time column: {lab_time_col}")
    print(f"Real-time time column: {rt_time_col}")

    # Convert to datetime just in case
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Drop rows with NaT in time column
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort by time
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Identify rt columns to check for all NA
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]

    print("Aligning data...")
    # Merge asof
    merged_df = pd.merge_asof(
        lab_df, rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Drop rows where all real-time features are missing
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]

    # We only drop if we actually aligned something, but just in case, we do dropna
    if rt_cols_in_merged:
        # Check if the generated column names actually exist in merged_df to avoid KeyError
        valid_cols = [c for c in rt_cols_in_merged if c in merged_df.columns]
        if valid_cols:
            merged_df = merged_df.dropna(subset=valid_cols, how='all')

    print(f"Saving aligned data to {output_file}...")
    merged_df.to_excel(output_file, index=False)
    print("Done!")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Align laboratory and real-time data for soft sensing.')
    parser.add_argument('lab_data_file', help='Path to the laboratory data excel file.')
    parser.add_argument('rt_data_file', help='Path to the real-time data excel file.')
    parser.add_argument('-o', '--output', dest='output_file', required=True, help='Path to the output aligned excel file.')

    args = parser.parse_args()
    align_data(args.lab_data_file, args.rt_data_file, args.output_file)
