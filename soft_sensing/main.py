import argparse
import pandas as pd
import sys

def find_time_column(df):
    """Find the time column in a dataframe based on type or common headers."""
    # First check if any column is datetime type
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Then check common headers (case-insensitive)
    common_headers = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_headers:
            return col

    # Try to convert columns to datetime and see if it works
    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                # Attempt to convert a small sample first
                pd.to_datetime(df[col].dropna().head())
                return col
            except (ValueError, TypeError):
                continue

    return None

def main():
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing tasks.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data Excel file")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file")
    parser.add_argument("target_col", nargs="?", default=None, help="Optional target column name")
    parser.add_argument("-o", "--output", dest="output_file", required=True, help="Path to the output Excel file")

    args = parser.parse_args()

    print(f"Loading laboratory data from {args.lab_data_file}...")
    try:
        lab_df = pd.read_excel(args.lab_data_file)
    except Exception as e:
        print(f"Error reading {args.lab_data_file}: {e}")
        sys.exit(1)

    print(f"Loading real-time data from {args.rt_data_file}...")
    try:
        rt_df = pd.read_excel(args.rt_data_file)
    except Exception as e:
        print(f"Error reading {args.rt_data_file}: {e}")
        sys.exit(1)

    lab_time_col = find_time_column(lab_df)
    if not lab_time_col:
        print("Could not detect a time column in the laboratory data file.")
        sys.exit(1)
    print(f"Detected time column in lab data: '{lab_time_col}'")

    rt_time_col = find_time_column(rt_df)
    if not rt_time_col:
        print("Could not detect a time column in the real-time data file.")
        sys.exit(1)
    print(f"Detected time column in real-time data: '{rt_time_col}'")

    # Ensure time columns are datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort data by time
    lab_df = lab_df.sort_values(by=lab_time_col).reset_index(drop=True)
    rt_df = rt_df.sort_values(by=rt_time_col).reset_index(drop=True)

    # Rename lab time col to match rt time col for merging if they differ
    if lab_time_col != rt_time_col:
        lab_df = lab_df.rename(columns={lab_time_col: rt_time_col})

    # Optional target column handling
    if args.target_col:
        if args.target_col not in lab_df.columns and args.target_col != rt_time_col:
             print(f"Warning: Target column '{args.target_col}' not found in lab data. Available columns: {list(lab_df.columns)}")

    print("Aligning data using nearest timestamps...")
    # Merge asof: for each row in lab_df, find the closest row in rt_df
    # We use direction='nearest' to get the closest real-time reading for each lab reading
    merged_df = pd.merge_asof(lab_df, rt_df, on=rt_time_col, direction='nearest')

    print(f"Writing aligned data to {args.output_file}...")
    try:
        merged_df.to_excel(args.output_file, index=False)
        print("Success!")
    except Exception as e:
        print(f"Error writing to {args.output_file}: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
