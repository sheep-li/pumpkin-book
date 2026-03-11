import argparse
import pandas as pd
import sys
import numpy as np

def find_time_column(df):
    """Find the column that represents time in a dataframe."""
    # Check for explicit datetime columns
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check for columns by name
    time_keywords = ['time', 'date', '时间', 'timestamp']
    for col in df.columns:
        if str(col).lower() in time_keywords:
            # Try to convert to datetime
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except (ValueError, TypeError):
                continue

    return None

def main():
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data for soft sensing.")
    parser.add_argument("lab_data", help="Path to the laboratory data file (.xlsx)")
    parser.add_argument("rt_data", help="Path to the real-time data file (.xlsx)")
    parser.add_argument("target_col", nargs="?", default=None, help="Optional target column name")
    parser.add_argument("-o", "--output", required=True, help="Path for the output aligned file (.xlsx)")

    args = parser.parse_args()

    print(f"Reading laboratory data from {args.lab_data}...")
    try:
        lab_df = pd.read_excel(args.lab_data)
    except Exception as e:
        print(f"Error reading {args.lab_data}: {e}")
        sys.exit(1)

    print(f"Reading real-time data from {args.rt_data}...")
    try:
        rt_df = pd.read_excel(args.rt_data)
    except Exception as e:
        print(f"Error reading {args.rt_data}: {e}")
        sys.exit(1)

    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    if not lab_time_col:
        print("Could not detect a time column in the laboratory data. Please ensure it has a column named 'time', 'date', or '时间', or format the column as datetime in Excel.")
        sys.exit(1)

    if not rt_time_col:
        print("Could not detect a time column in the real-time data. Please ensure it has a column named 'time', 'date', or '时间', or format the column as datetime in Excel.")
        sys.exit(1)

    print(f"Detected time column '{lab_time_col}' in laboratory data.")
    print(f"Detected time column '{rt_time_col}' in real-time data.")

    # Sort both dataframes by time
    lab_df = lab_df.sort_values(by=lab_time_col).reset_index(drop=True)
    rt_df = rt_df.sort_values(by=rt_time_col).reset_index(drop=True)

    # Check for duplicated times and handle them (merge_asof requires unique/sorted times on right df usually, or at least sorted)
    # pandas merge_asof requires the key to be sorted

    print("Aligning data using nearest timestamps...")

    # Rename time columns to be consistent for merge_asof if they are different,
    # but we can use left_on and right_on
    try:
        # Align lab data (usually lower frequency) with real-time data (higher frequency)
        # We want to find the nearest real-time data point for each lab data point
        merged_df = pd.merge_asof(
            lab_df,
            rt_df,
            left_on=lab_time_col,
            right_on=rt_time_col,
            direction='nearest',
            suffixes=('_lab', '_rt')
        )
    except Exception as e:
        print(f"Error during data alignment: {e}")
        sys.exit(1)

    print(f"Saving aligned data to {args.output}...")
    try:
        merged_df.to_excel(args.output, index=False)
        print(f"Successfully aligned {len(merged_df)} records.")
    except Exception as e:
        print(f"Error saving to {args.output}: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
