import argparse
import pandas as pd
import numpy as np
import sys

def find_timestamp_column(df):
    # 1. Check for datetime dtype
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check for keywords
    keywords = ['time', 'timestamp', 'date', 'datetime', '时间']
    for col in df.columns:
        if any(keyword in str(col).lower() for keyword in keywords):
            return col

    return None

def main():
    parser = argparse.ArgumentParser(description="Align low-frequency lab data with high-frequency real-time data.")
    parser.add_argument("lab_data_file", help="Path to the low-frequency lab data Excel file.")
    parser.add_argument("rt_data_file", help="Path to the high-frequency real-time data Excel file.")
    parser.add_argument("-o", "--output", dest="output_file", required=True, help="Path to the output aligned Excel file.")

    args = parser.parse_args()

    print(f"Loading lab data from {args.lab_data_file}...")
    try:
        lab_df = pd.read_excel(args.lab_data_file)
    except Exception as e:
        print(f"Error reading lab data file: {e}")
        sys.exit(1)

    print(f"Loading real-time data from {args.rt_data_file}...")
    try:
        rt_df = pd.read_excel(args.rt_data_file)
    except Exception as e:
        print(f"Error reading real-time data file: {e}")
        sys.exit(1)

    lab_time_col = find_timestamp_column(lab_df)
    rt_time_col = find_timestamp_column(rt_df)

    if not lab_time_col:
        print("Could not automatically detect timestamp column in lab data.")
        sys.exit(1)
    if not rt_time_col:
        print("Could not automatically detect timestamp column in real-time data.")
        sys.exit(1)

    print(f"Detected timestamp column in lab data: '{lab_time_col}'")
    print(f"Detected timestamp column in real-time data: '{rt_time_col}'")

    # Convert to datetime and sort
    try:
        lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    except Exception as e:
        print(f"Error converting lab data timestamp column to datetime: {e}")
        sys.exit(1)

    try:
        rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])
    except Exception as e:
        print(f"Error converting real-time data timestamp column to datetime: {e}")
        sys.exit(1)

    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    if lab_time_col != rt_time_col:
        rt_df = rt_df.rename(columns={rt_time_col: lab_time_col})

    time_col = lab_time_col

    print("Aligning data...")
    aligned_df = pd.merge_asof(lab_df, rt_df, on=time_col, direction='backward')

    print(f"Saving aligned data to {args.output_file}...")
    try:
        aligned_df.to_excel(args.output_file, index=False)
        print("Done!")
    except Exception as e:
        print(f"Error saving aligned data: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
