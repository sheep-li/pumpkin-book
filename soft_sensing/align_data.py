import pandas as pd
import argparse
import sys
import os

def find_time_column(df):
    candidates = ['time', 'timestamp', 'date', 'datetime', '时间']
    # Check for exact matches
    for col in df.columns:
        if str(col).lower() in candidates:
            return col

    # Check for datetime type columns
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
    return None

def align_data(lab_file, realtime_file, output_file, lab_time_col=None, rt_time_col=None):
    try:
        print(f"Loading lab data from {lab_file}...")
        lab_df = pd.read_excel(lab_file)
        print(f"Loading realtime data from {realtime_file}...")
        rt_df = pd.read_excel(realtime_file)

        # Identify time columns
        if not lab_time_col:
            lab_time_col = find_time_column(lab_df)

        if not rt_time_col:
            rt_time_col = find_time_column(rt_df)

        # Fallback if no time column found
        if not lab_time_col:
             lab_time_col = lab_df.columns[0]
             print(f"Warning: Could not auto-detect time column in lab file. Using first column '{lab_time_col}'.")

        if not rt_time_col:
             rt_time_col = rt_df.columns[0]
             print(f"Warning: Could not auto-detect time column in realtime file. Using first column '{rt_time_col}'.")

        print(f"Using '{lab_time_col}' as time column for lab data.")
        print(f"Using '{rt_time_col}' as time column for realtime data.")

        # Ensure time columns are datetime objects
        try:
            lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
        except Exception as e:
             print(f"Error converting column '{lab_time_col}' to datetime in lab file: {e}")
             sys.exit(1)

        try:
            rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])
        except Exception as e:
             print(f"Error converting column '{rt_time_col}' to datetime in realtime file: {e}")
             sys.exit(1)

        # Sort by time
        lab_df = lab_df.sort_values(by=lab_time_col)
        rt_df = rt_df.sort_values(by=rt_time_col)

        # Rename realtime time column to match lab time column for merging if different
        rt_df_renamed = rt_df.copy()
        if lab_time_col != rt_time_col:
            rt_df_renamed = rt_df.rename(columns={rt_time_col: lab_time_col})

        # Merge asof
        # Lab data is usually sparse (left), realtime is dense (right).
        # We want to find the closest realtime record at or before the lab sample time.
        print("Aligning data...")
        aligned_df = pd.merge_asof(lab_df, rt_df_renamed, on=lab_time_col, direction='backward')

        print(f"Saving aligned data to {output_file}...")
        aligned_df.to_excel(output_file, index=False)
        print("Done.")

    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align lab data with realtime data based on timestamps.")
    parser.add_argument("lab_file", help="Path to the lab data Excel file (low frequency)")
    parser.add_argument("realtime_file", help="Path to the realtime data Excel file (high frequency)")
    parser.add_argument("output_file", help="Path to save the aligned Excel file")
    parser.add_argument("--lab_time_col", help="Name of the timestamp column in lab file (optional)")
    parser.add_argument("--rt_time_col", help="Name of the timestamp column in realtime file (optional)")

    args = parser.parse_args()

    align_data(args.lab_file, args.realtime_file, args.output_file, args.lab_time_col, args.rt_time_col)
