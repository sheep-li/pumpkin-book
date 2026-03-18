import argparse
import pandas as pd
import sys
import numpy as np
from datetime import datetime

def find_time_column(df, filename):
    time_keywords = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']

    # Check for datetime dtype
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check for keywords in column names
    for col in df.columns:
        if any(keyword in str(col).lower() for keyword in time_keywords):
            # Try to convert to datetime
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except (ValueError, TypeError):
                continue

    # If not found, raise an error
    raise ValueError(f"Could not automatically detect a time column in {filename}. Please ensure the file has a time-related column.")

def align_data(lab_file, rt_file, output_file, target_col=None):
    try:
        print(f"Reading laboratory data from {lab_file}...")
        lab_df = pd.read_excel(lab_file)
        print(f"Reading real-time data from {rt_file}...")
        rt_df = pd.read_excel(rt_file)
    except Exception as e:
        print(f"Error reading input files: {e}")
        sys.exit(1)

    try:
        lab_time_col = find_time_column(lab_df, lab_file)
        rt_time_col = find_time_column(rt_df, rt_file)
    except ValueError as e:
        print(e)
        sys.exit(1)

    print(f"Detected lab time column: {lab_time_col}")
    print(f"Detected real-time time column: {rt_time_col}")

    # Sort dataframes by time column
    lab_df = lab_df.sort_values(by=lab_time_col).dropna(subset=[lab_time_col])
    rt_df = rt_df.sort_values(by=rt_time_col).dropna(subset=[rt_time_col])

    # Convert both time columns to the same name for merge_asof if they are different
    # However, merge_asof allows specifying left_on and right_on

    print("Aligning data using nearest timestamps...")
    # Using merge_asof with direction='nearest'
    merged_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='nearest')

    # Reorder columns if target_col is provided to make it easy to see
    if target_col and target_col in merged_df.columns:
        cols = list(merged_df.columns)
        cols.insert(1, cols.pop(cols.index(target_col)))
        merged_df = merged_df[cols]

    try:
        print(f"Saving aligned data to {output_file}...")
        merged_df.to_excel(output_file, index=False)
        print("Data alignment complete and saved successfully.")
    except Exception as e:
        print(f"Error saving output file: {e}")
        sys.exit(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data for soft sensing tasks based on timestamps.")
    parser.add_argument("lab_data_file", type=str, help="Path to the laboratory data Excel file (.xlsx)")
    parser.add_argument("rt_data_file", type=str, help="Path to the real-time data Excel file (.xlsx)")
    parser.add_argument("target_col", type=str, nargs='?', default=None, help="Optional target column name")
    parser.add_argument("-o", "--output", dest="output_file", type=str, required=True, help="Path for the output Excel file (.xlsx)")

    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.output_file, args.target_col)
