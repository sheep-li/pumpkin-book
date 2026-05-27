import argparse
import pandas as pd
import numpy as np
import sys

def detect_time_column(df):
    common_names = ['time', 'date', 'timestamp', '时间', '日期']

    # Check common names first (case-insensitive)
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # If not found, try parsing the first 10 rows
    for col in df.columns:
        # Exclude numeric types to prevent parsing integers/floats as timestamps
        if pd.api.types.is_numeric_dtype(df[col]):
            continue

        try:
            # Try to parse the first up to 10 non-null values
            sample = df[col].dropna().head(10)
            if len(sample) > 0:
                pd.to_datetime(sample)
                return col
        except:
            continue

    return None

def align_data(lab_file, rt_file, output_file):
    print(f"Loading lab data from {lab_file}...")
    try:
        lab_df = pd.read_excel(lab_file)
    except Exception as e:
        print(f"Error reading lab data: {e}")
        sys.exit(1)

    print(f"Loading real-time data from {rt_file}...")
    try:
        rt_df = pd.read_excel(rt_file)
    except Exception as e:
        print(f"Error reading real-time data: {e}")
        sys.exit(1)

    # Detect time columns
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

    # Convert to datetime and coerce errors to NaT
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col], errors='coerce')
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col], errors='coerce')

    # Drop rows with NaT in time column
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort by time column
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Determine the columns to check for unmatched rows from RT data
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]

    print("Aligning data...")
    # Merge asof
    try:
        merged_df = pd.merge_asof(
            lab_df,
            rt_df,
            left_on=lab_time_col,
            right_on=rt_time_col,
            direction='backward',
            suffixes=('', '_rt')
        )
    except ValueError as e:
        print(f"Error during merge_asof: {e}")
        sys.exit(1)

    # Determine actual column names in the merged dataframe
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]

    # Drop unmatched rows (where RT columns are all NaN after merge)
    if len(rt_cols_in_merged) > 0:
        merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    print(f"Saving aligned data to {output_file}...")
    try:
        merged_df.to_excel(output_file, index=False)
        print("Data alignment completed successfully.")
    except Exception as e:
        print(f"Error saving output file: {e}")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Data alignment tool for soft sensing tasks.")
    parser.add_argument('lab_data_file', type=str, help='Path to the laboratory data .xlsx file.')
    parser.add_argument('rt_data_file', type=str, help='Path to the real-time data .xlsx file.')
    parser.add_argument('-o', '--output', type=str, required=True, help='Path to the output .xlsx file.')

    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.output)

if __name__ == '__main__':
    main()
