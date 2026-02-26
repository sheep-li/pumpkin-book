import pandas as pd
import argparse
import os
import sys

def find_time_column(df, filename):
    """
    Attempts to identify the timestamp column.
    1. Checks for columns containing 'time', 'date', 'ts' (case insensitive).
    2. Defaults to the first column if no match found.
    """
    # Check for keywords
    for col in df.columns:
        if any(keyword in str(col).lower() for keyword in ['time', 'date', 'ts', 'timestamp']):
            return col

    # Default to first column
    print(f"Warning: Could not automatically identify time column in {filename}. Using the first column '{df.columns[0]}'.")
    return df.columns[0]

def align_datasets(lab_path, realtime_path, output_path, tolerance_minutes=10):
    """
    Aligns lab data with real-time data based on timestamps.
    """
    print(f"Loading lab data from {lab_path}...")
    try:
        lab_df = pd.read_excel(lab_path)
    except Exception as e:
        print(f"Error reading {lab_path}: {e}")
        return False

    print(f"Loading real-time data from {realtime_path}...")
    try:
        rt_df = pd.read_excel(realtime_path)
    except Exception as e:
        print(f"Error reading {realtime_path}: {e}")
        return False

    # Identify time columns
    lab_time_col = find_time_column(lab_df, lab_path)
    rt_time_col = find_time_column(rt_df, realtime_path)

    print(f"Using '{lab_time_col}' as time column for Lab Data.")
    print(f"Using '{rt_time_col}' as time column for Real-time Data.")

    # Convert to datetime
    try:
        lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
        rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])
    except Exception as e:
        print(f"Error converting columns to datetime: {e}")
        return False

    # Sort by time (required for merge_asof)
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Perform alignment
    # merge_asof will take the last available real-time data before or exactly at the lab sample time.
    # direction='nearest' finds the closest time point.
    # Usually for soft sensing, 'backward' is safer (causality), but 'nearest' is often used if sampling delay is accounted for.
    # Let's use 'nearest' with a tolerance as a robust default, or maybe 'backward'.
    # 'backward' ensures we don't use future data to predict past events (if real-time data is strictly historical).
    # However, lab results are often delayed. If the timestamp is "sampling time", then 'nearest' or 'backward' is fine.
    # If timestamp is "analysis time", we definitely need 'backward'.
    # Assuming timestamp is "sampling time", 'nearest' is acceptable if the real-time data frequency is high.

    print(f"Aligning data... (Tolerance: {tolerance_minutes} minutes)")

    # Rename time columns to avoid collision if they have different names but we want to keep them,
    # or let merge_asof handle it. usage: left_on, right_on.

    try:
        aligned_df = pd.merge_asof(
            lab_df,
            rt_df,
            left_on=lab_time_col,
            right_on=rt_time_col,
            direction='nearest',
            tolerance=pd.Timedelta(minutes=tolerance_minutes)
        )
    except Exception as e:
        print(f"Error during alignment: {e}")
        return False

    # Save output
    print(f"Saving aligned data to {output_path}...")
    try:
        aligned_df.to_excel(output_path, index=False)
        print("Success!")
        return True
    except Exception as e:
        print(f"Error saving output: {e}")
        return False

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align Lab Data with Real-time Data.")
    parser.add_argument("lab_file", help="Path to the Lab Data Excel file")
    parser.add_argument("realtime_file", help="Path to the Real-time Data Excel file")
    parser.add_argument("--output", "-o", default="aligned_data.xlsx", help="Path for the output file")
    parser.add_argument("--tolerance", "-t", type=int, default=15, help="Time tolerance in minutes for alignment")

    args = parser.parse_args()

    if not os.path.exists(args.lab_file):
        print(f"Error: File '{args.lab_file}' not found.")
        sys.exit(1)

    if not os.path.exists(args.realtime_file):
        print(f"Error: File '{args.realtime_file}' not found.")
        sys.exit(1)

    success = align_datasets(args.lab_file, args.realtime_file, args.output, args.tolerance)

    if not success:
        sys.exit(1)
