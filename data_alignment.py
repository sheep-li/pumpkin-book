import pandas as pd
import argparse
import sys
import os

def find_time_column(df):
    """
    Heuristically find the time column in a dataframe.
    Checks for datetime dtype first, then common names.
    """
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if any(name in str(col).lower() for name in common_names):
            try:
                # Test if it can be converted to datetime
                pd.to_datetime(df[col].iloc[:10])
                return col
            except (ValueError, TypeError):
                continue

    # Fallback to parsing first few rows
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
             continue
        try:
             pd.to_datetime(df[col].iloc[:10])
             return col
        except (ValueError, TypeError):
             continue

    return None

def align_data(lab_path, rt_path, output_path):
    print(f"Loading lab data from {lab_path}...")
    lab_df = pd.read_excel(lab_path)

    print(f"Loading real-time data from {rt_path}...")
    rt_df = pd.read_excel(rt_path)

    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    if not lab_time_col:
        print("Error: Could not automatically detect time column in lab data.")
        sys.exit(1)
    if not rt_time_col:
        print("Error: Could not automatically detect time column in real-time data.")
        sys.exit(1)

    print(f"Detected time column in lab data: '{lab_time_col}'")
    print(f"Detected time column in real-time data: '{rt_time_col}'")

    # Ensure datetime type
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Drop rows with NaT in time columns
    initial_lab_len = len(lab_df)
    lab_df = lab_df.dropna(subset=[lab_time_col])
    if len(lab_df) < initial_lab_len:
        print(f"Dropped {initial_lab_len - len(lab_df)} rows with missing time in lab data.")

    initial_rt_len = len(rt_df)
    rt_df = rt_df.dropna(subset=[rt_time_col])
    if len(rt_df) < initial_rt_len:
         print(f"Dropped {initial_rt_len - len(rt_df)} rows with missing time in real-time data.")

    # Sort by time
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Merge asof
    print("Aligning data using backward merge_asof...")
    # lab_df is left because it's usually sparse target measurements
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    print(f"Saving aligned data to {output_path}...")
    merged_df.to_excel(output_path, index=False)
    print("Done!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing tasks.")
    parser.add_argument('lab_data', help="Path to the laboratory data .xlsx file")
    parser.add_argument('rt_data', help="Path to the real-time data .xlsx file")
    parser.add_argument('-o', '--output', default='aligned_output.xlsx', help="Path for the output aligned .xlsx file")

    args = parser.parse_args()

    if not os.path.exists(args.lab_data):
        print(f"Error: Lab data file '{args.lab_data}' not found.")
        sys.exit(1)
    if not os.path.exists(args.rt_data):
        print(f"Error: Real-time data file '{args.rt_data}' not found.")
        sys.exit(1)

    align_data(args.lab_data, args.rt_data, args.output)
