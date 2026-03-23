import argparse
import pandas as pd
import numpy as np

def find_time_column(df):
    """
    Find the time column in a DataFrame based on dtype or common column names.
    Returns the name of the time column, or None if not found.
    """
    # Check for datetime dtypes
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check for common names
    common_names = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    return None

def align_data(lab_data_file, rt_data_file, output_file, target_col=None):
    # Read excel files
    print(f"Reading lab data from {lab_data_file}...")
    lab_df = pd.read_excel(lab_data_file)
    print(f"Reading real-time data from {rt_data_file}...")
    rt_df = pd.read_excel(rt_data_file)

    # Find time columns
    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    if not lab_time_col:
        raise ValueError("Could not automatically detect time column in lab data.")
    if not rt_time_col:
        raise ValueError("Could not automatically detect time column in real-time data.")

    print(f"Detected time column in lab data: {lab_time_col}")
    print(f"Detected time column in real-time data: {rt_time_col}")

    # Convert to datetime and sort
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Merge using asof
    print("Aligning data...")
    # lab data is left, rt data is right
    merged_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='nearest')

    # Export to excel
    print(f"Exporting to {output_file}...")
    merged_df.to_excel(output_file, index=False)
    print("Done.")

def main():
    parser = argparse.ArgumentParser(description='Align laboratory and real-time data based on time.')
    parser.add_argument('lab_data_file', help='Path to laboratory data Excel file')
    parser.add_argument('rt_data_file', help='Path to real-time data Excel file')
    parser.add_argument('target_col', nargs='?', default=None, help='Optional target column name')
    parser.add_argument('-o', '--output', required=True, help='Output aligned Excel file path')

    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.output, args.target_col)

if __name__ == '__main__':
    main()
