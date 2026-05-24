import argparse
import pandas as pd
import numpy as np
import sys

def detect_time_column(df):
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # Try parsing first 10 rows
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except:
            pass
    return None

def align_data(lab_file, rt_file, output_file):
    print(f"Reading lab data from {lab_file}...")
    try:
        lab_df = pd.read_excel(lab_file)
    except Exception as e:
        print(f"Error reading lab data: {e}")
        sys.exit(1)

    print(f"Reading real-time data from {rt_file}...")
    try:
        rt_df = pd.read_excel(rt_file)
    except Exception as e:
        print(f"Error reading real-time data: {e}")
        sys.exit(1)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    if not lab_time_col:
        print("Could not detect time column in lab data.")
        sys.exit(1)
    if not rt_time_col:
        print("Could not detect time column in real-time data.")
        sys.exit(1)

    print(f"Detected time column in lab data: '{lab_time_col}'")
    print(f"Detected time column in real-time data: '{rt_time_col}'")

    # Convert to datetime, coercing errors to NaT
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col], errors='coerce')
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col], errors='coerce')

    # Drop NaT in time columns
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort by time column
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Prepare for merging
    # Identify columns from rt_df to check for NA after merge
    rt_cols_to_check = [col for col in rt_df.columns if col != rt_time_col]

    # We will use left_on and right_on
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # After merge_asof with identical time column names, merge_asof doesn't add suffix to right_on
    # So we need to figure out the actual column names in merged_df for rt_cols_to_check
    actual_rt_cols = []
    for col in rt_cols_to_check:
        if col in lab_df.columns and col != lab_time_col:
            actual_rt_cols.append(f"{col}_rt")
        else:
            actual_rt_cols.append(col)

    # Filter out columns that don't exist (just in case)
    actual_rt_cols = [col for col in actual_rt_cols if col in merged_df.columns]

    if len(actual_rt_cols) > 0:
        merged_df = merged_df.dropna(subset=actual_rt_cols, how='all')

    try:
        merged_df.to_excel(output_file, index=False)
        print(f"Successfully aligned data and saved to {output_file}")
    except Exception as e:
        print(f"Error saving output file: {e}")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data .xlsx file")
    parser.add_argument("rt_data_file", help="Path to the real-time data .xlsx file")
    parser.add_argument("-o", "--output", dest="output_file", required=True, help="Path to save the output .xlsx file")

    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.output_file)

if __name__ == "__main__":
    main()
