import argparse
import pandas as pd
import numpy as np
import sys
import warnings

warnings.filterwarnings('ignore', category=UserWarning, module='openpyxl')

def find_time_column(df, filename):
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    # 1. Check for common headers
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # 2. Try parsing the first 10 rows using pd.to_datetime (excluding purely numeric columns)
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except Exception:
            pass

    raise ValueError(f"Could not automatically detect a time column in {filename}. Please ensure your file has a time column with a recognizable name or format.")

def main():
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data based on timestamps.")
    parser.add_argument("lab_data", help="Path to the laboratory data .xlsx file (base, less frequent)")
    parser.add_argument("rt_data", help="Path to the real-time data .xlsx file (more frequent)")
    parser.add_argument("-o", "--output", default="aligned_data.xlsx", help="Path to the output .xlsx file (default: aligned_data.xlsx)")

    args = parser.parse_args()

    print(f"Reading laboratory data from: {args.lab_data}")
    try:
        lab_df = pd.read_excel(args.lab_data)
    except Exception as e:
        print(f"Error reading {args.lab_data}: {e}")
        sys.exit(1)

    print(f"Reading real-time data from: {args.rt_data}")
    try:
        rt_df = pd.read_excel(args.rt_data)
    except Exception as e:
        print(f"Error reading {args.rt_data}: {e}")
        sys.exit(1)

    # Detect time columns
    lab_time_col = find_time_column(lab_df, args.lab_data)
    rt_time_col = find_time_column(rt_df, args.rt_data)

    print(f"Detected time column in laboratory data: '{lab_time_col}'")
    print(f"Detected time column in real-time data: '{rt_time_col}'")

    # Convert time columns to datetime, coercing errors to NaT
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col], errors='coerce')
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col], errors='coerce')

    # Drop rows with NaT in time column
    initial_lab_len = len(lab_df)
    lab_df = lab_df.dropna(subset=[lab_time_col])
    if len(lab_df) < initial_lab_len:
        print(f"Dropped {initial_lab_len - len(lab_df)} rows with missing/invalid timestamps in laboratory data.")

    initial_rt_len = len(rt_df)
    rt_df = rt_df.dropna(subset=[rt_time_col])
    if len(rt_df) < initial_rt_len:
        print(f"Dropped {initial_rt_len - len(rt_df)} rows with missing/invalid timestamps in real-time data.")

    # Sort dataframes by time column (required for merge_asof)
    lab_df = lab_df.sort_values(by=lab_time_col).reset_index(drop=True)
    rt_df = rt_df.sort_values(by=rt_time_col).reset_index(drop=True)

    # Perform alignment using merge_asof
    # Laboratory data is base (left), real-time data is matched (right)
    # direction='backward' matches the closest rt_time <= lab_time
    print("Aligning data...")
    if lab_time_col == rt_time_col:
        aligned_df = pd.merge_asof(
            lab_df,
            rt_df,
            on=lab_time_col,
            direction='backward',
            suffixes=('', '_rt')
        )
        rt_cols_to_check = [c for c in rt_df.columns if c != lab_time_col]
        check_cols = [c + '_rt' if c in lab_df.columns else c for c in rt_cols_to_check]
    else:
        aligned_df = pd.merge_asof(
            lab_df,
            rt_df,
            left_on=lab_time_col,
            right_on=rt_time_col,
            direction='backward',
            suffixes=('', '_rt')
        )
        rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]
        check_cols = [c + '_rt' if c in lab_df.columns else c for c in rt_cols_to_check]

    if len(check_cols) > 0:
        initial_aligned_len = len(aligned_df)
        aligned_df = aligned_df.dropna(subset=check_cols, how='all')
        if len(aligned_df) < initial_aligned_len:
            print(f"Dropped {initial_aligned_len - len(aligned_df)} rows where no real-time data could be matched.")

    # Save to output file
    try:
        aligned_df.to_excel(args.output, index=False)
        print(f"Successfully aligned data and saved to: {args.output}")
    except Exception as e:
        print(f"Error saving output file: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
