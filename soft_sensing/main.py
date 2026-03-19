import argparse
import sys

import pandas as pd

def parse_args():
    parser = argparse.ArgumentParser(description="Soft Sensing Data Alignment Tool")
    parser.add_argument("lab_data", help="Path to the laboratory data file (.xlsx)")
    parser.add_argument("rt_data", help="Path to the real-time data file (.xlsx)")
    parser.add_argument("target_col", nargs="?", default=None, help="Target column name (optional)")
    parser.add_argument("-o", "--output", required=True, help="Path to the output file (.xlsx)")
    return parser.parse_args()

def detect_time_column(df, filename):
    time_keywords = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']

    # 1. Check for datetime dtypes
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check column names against keywords (case-insensitive)
    for col in df.columns:
        col_lower = str(col).lower()
        if any(keyword in col_lower for keyword in time_keywords):
            return col

    # 3. If no match found, raise an error
    raise ValueError(f"Could not automatically detect a time column in {filename}.")

def main():
    args = parse_args()

    print(f"Loading laboratory data from {args.lab_data}...")
    try:
        lab_df = pd.read_excel(args.lab_data)
    except Exception as e:
        print(f"Error loading lab data: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading real-time data from {args.rt_data}...")
    try:
        rt_df = pd.read_excel(args.rt_data)
    except Exception as e:
        print(f"Error loading real-time data: {e}", file=sys.stderr)
        sys.exit(1)

    lab_time_col = detect_time_column(lab_df, args.lab_data)
    rt_time_col = detect_time_column(rt_df, args.rt_data)

    print(f"Detected lab time column: '{lab_time_col}'")
    print(f"Detected real-time time column: '{rt_time_col}'")

    # Ensure time columns are datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort dataframes by time column
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Make the time column name consistent if they differ
    if lab_time_col != rt_time_col:
        rt_df = rt_df.rename(columns={rt_time_col: lab_time_col})

    # Optional: if a target_col is provided, we can ensure it exists
    if args.target_col:
        if args.target_col not in lab_df.columns and args.target_col not in rt_df.columns:
            print(f"Warning: Target column '{args.target_col}' not found in either dataset.")

    # Merge asof nearest
    print("Aligning data using nearest timestamps...")
    try:
        merged_df = pd.merge_asof(lab_df, rt_df, on=lab_time_col, direction="nearest")
    except Exception as e:
        print(f"Error during data alignment: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Exporting aligned data to {args.output}...")
    try:
        merged_df.to_excel(args.output, index=False)
        print("Export successful!")
    except Exception as e:
        print(f"Error exporting data to excel: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
