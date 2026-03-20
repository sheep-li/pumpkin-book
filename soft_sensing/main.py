import argparse
import pandas as pd
import numpy as np
import sys

def find_time_column(df):
    """
    Find the time column in a dataframe based on dtype or common names.
    Common names: 'time', 'date', '时间', '日期', 'timestamp', 'datetime'
    """
    # First, check if there's any datetime column
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Second, check common names (case-insensitive)
    common_names = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # Third, check if any column name contains common names
    for col in df.columns:
        for name in common_names:
            if name in str(col).lower():
                return col

    return None

def main():
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing tasks.")
    parser.add_argument('lab_data', help="Laboratory data Excel file (.xlsx)")
    parser.add_argument('rt_data', help="Real-time data Excel file (.xlsx)")
    parser.add_argument('target_col', nargs='?', default=None, help="Target column name (optional)")
    parser.add_argument('-o', '--output', required=True, help="Output Excel file (.xlsx)")

    args = parser.parse_args()

    print(f"Loading lab data from {args.lab_data}...")
    try:
        lab_df = pd.read_excel(args.lab_data)
    except Exception as e:
        print(f"Error loading lab data: {e}")
        sys.exit(1)

    print(f"Loading real-time data from {args.rt_data}...")
    try:
        rt_df = pd.read_excel(args.rt_data)
    except Exception as e:
        print(f"Error loading real-time data: {e}")
        sys.exit(1)

    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    if not lab_time_col:
        print("Error: Could not automatically detect time column in laboratory data.")
        sys.exit(1)

    if not rt_time_col:
        print("Error: Could not automatically detect time column in real-time data.")
        sys.exit(1)

    print(f"Detected time column in lab data: '{lab_time_col}'")
    print(f"Detected time column in real-time data: '{rt_time_col}'")

    # Convert to datetime and sort
    try:
        lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
        lab_df = lab_df.sort_values(by=lab_time_col).reset_index(drop=True)
    except Exception as e:
        print(f"Error converting lab time column to datetime: {e}")
        sys.exit(1)

    try:
        rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])
        rt_df = rt_df.sort_values(by=rt_time_col).reset_index(drop=True)
    except Exception as e:
        print(f"Error converting real-time time column to datetime: {e}")
        sys.exit(1)

    # Standardize time column name for merging
    if lab_time_col != rt_time_col:
        rt_df = rt_df.rename(columns={rt_time_col: lab_time_col})

    print("Aligning data using pandas.merge_asof(direction='nearest')...")
    # Perform merge_asof
    # Lab data is typically sparser than real-time data, so we align real-time data to lab data
    try:
        merged_df = pd.merge_asof(lab_df, rt_df, on=lab_time_col, direction='nearest')
    except Exception as e:
        print(f"Error during alignment: {e}")
        sys.exit(1)

    print(f"Saving aligned data to {args.output}...")
    try:
        merged_df.to_excel(args.output, index=False)
        print("Done!")
    except Exception as e:
        print(f"Error saving output file: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
