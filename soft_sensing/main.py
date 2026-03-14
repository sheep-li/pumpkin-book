import argparse
import pandas as pd
import sys

def find_time_column(df):
    """
    Automatically detect the time column.
    Checks for common headers ('time', 'date', '时间', '日期') or datetime datatypes.
    """
    common_headers = ['time', 'date', '时间', '日期']

    # Check by column name
    for col in df.columns:
        if str(col).lower() in common_headers:
            return col

    # Check by datatype
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    return None

def main():
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data for soft sensing tasks.")
    parser.add_argument('lab_data_file', help="Path to the laboratory data Excel file")
    parser.add_argument('rt_data_file', help="Path to the real-time data Excel file")
    parser.add_argument('target_col', nargs='?', default=None, help="Optional target column name")
    parser.add_argument('-o', '--output', dest='output_file', required=True, help="Path to the output Excel file")

    args = parser.parse_args()

    print(f"Loading laboratory data from {args.lab_data_file}...")
    try:
        lab_df = pd.read_excel(args.lab_data_file)
    except Exception as e:
        print(f"Error reading lab data: {e}")
        sys.exit(1)

    print(f"Loading real-time data from {args.rt_data_file}...")
    try:
        rt_df = pd.read_excel(args.rt_data_file)
    except Exception as e:
        print(f"Error reading real-time data: {e}")
        sys.exit(1)

    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    if not lab_time_col:
        print("Error: Could not automatically detect a time column in the laboratory data.")
        sys.exit(1)

    if not rt_time_col:
        print("Error: Could not automatically detect a time column in the real-time data.")
        sys.exit(1)

    print(f"Detected time column in lab data: '{lab_time_col}'")
    print(f"Detected time column in real-time data: '{rt_time_col}'")

    # Convert to datetime if not already
    try:
        lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    except Exception as e:
        print(f"Error converting lab time column to datetime: {e}")
        sys.exit(1)

    try:
        rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])
    except Exception as e:
        print(f"Error converting real-time time column to datetime: {e}")
        sys.exit(1)

    # Sort both dataframes by time column
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    print("Aligning data based on nearest time...")
    # Use merge_asof to align data
    try:
        # Merge lab_df onto rt_df or vice versa?
        # Typically lab data is sparse and real-time data is dense.
        # We want to match real-time data to lab data timestamps.
        merged_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='nearest')
    except Exception as e:
        print(f"Error merging data: {e}")
        sys.exit(1)

    print(f"Saving merged data to {args.output_file}...")
    try:
        merged_df.to_excel(args.output_file, index=False)
    except Exception as e:
        print(f"Error saving output file: {e}")
        sys.exit(1)

    print("Data alignment complete.")

if __name__ == '__main__':
    main()
