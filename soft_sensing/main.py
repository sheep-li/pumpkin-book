import pandas as pd
import argparse
import sys

def parse_args():
    parser = argparse.ArgumentParser(description='Align lab data with real-time data based on timestamps.')
    parser.add_argument('lab_data_file', type=str, help='Path to the laboratory data Excel file (.xlsx).')
    parser.add_argument('rt_data_file', type=str, help='Path to the real-time data Excel file (.xlsx).')
    parser.add_argument('target_col', type=str, nargs='?', default=None, help='Target column for analysis (optional).')
    parser.add_argument('-o', '--output_file', type=str, required=True, help='Path to the output aligned data Excel file (.xlsx).')
    return parser.parse_args()

def find_time_col(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Try converting columns to datetime
    for col in df.columns:
        try:
            # We only check columns that could realistically be timestamps
            # to avoid false positives on numeric columns.
            if df[col].dtype == object or 'time' in str(col).lower() or 'date' in str(col).lower() or '时间' in str(col):
                pd.to_datetime(df[col])
                return col
        except:
            pass
    return None

def main():
    args = parse_args()

    try:
        print(f"Loading lab data from {args.lab_data_file}...")
        lab_df = pd.read_excel(args.lab_data_file)
        print(f"Loading real-time data from {args.rt_data_file}...")
        rt_df = pd.read_excel(args.rt_data_file)
    except Exception as e:
        print(f"Error loading files: {e}")
        sys.exit(1)

    lab_time_col = find_time_col(lab_df)
    rt_time_col = find_time_col(rt_df)

    if not lab_time_col:
        print("Could not find a datetime column in the lab data.")
        sys.exit(1)

    if not rt_time_col:
        print("Could not find a datetime column in the real-time data.")
        sys.exit(1)

    print(f"Identified lab time column: {lab_time_col}")
    print(f"Identified real-time time column: {rt_time_col}")

    # Ensure they are datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort by time
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    print("Aligning data using merge_asof...")
    # Use merge_asof to align. We align the lab data to the closest real-time data
    aligned_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='nearest')

    try:
        print(f"Saving aligned data to {args.output_file}...")
        aligned_df.to_excel(args.output_file, index=False)
        print("Done!")
    except Exception as e:
        print(f"Error saving output file: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main()
