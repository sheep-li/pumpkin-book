import argparse
import pandas as pd
import numpy as np
import sys

def detect_time_column(df):
    time_keywords = ['time', 'date', 'timestamp', '时间', '日期']

    # Check if already datetime
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check substrings
    for col in df.columns:
        if any(keyword in str(col).lower() for keyword in time_keywords):
            if not pd.api.types.is_numeric_dtype(df[col]):
                try:
                    pd.to_datetime(df[col].head(10))
                    return col
                except Exception:
                    pass

    # Fallback, parse first 10 rows
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            try:
                pd.to_datetime(df[col].head(10))
                return col
            except Exception:
                pass

    raise ValueError("Could not automatically detect a time column.")

def main():
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data.")
    parser.add_argument("lab_data", help="Path to laboratory data Excel file")
    parser.add_argument("rt_data", help="Path to real-time data Excel file")
    parser.add_argument("-o", "--output", required=True, help="Path to output Excel file")
    args = parser.parse_args()

    try:
        lab_df = pd.read_excel(args.lab_data)
        rt_df = pd.read_excel(args.rt_data)
    except Exception as e:
        print(f"Error reading files: {e}")
        sys.exit(1)

    try:
        lab_time_col = detect_time_column(lab_df)
        rt_time_col = detect_time_column(rt_df)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

    print(f"Detected lab time column: {lab_time_col}")
    print(f"Detected rt time column: {rt_time_col}")

    # Convert to datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Drop NaT
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort by time
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]

    # Align data
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Correctly resolve post-merge column names
    rt_cols_in_merged = [
        c + '_rt' if c in lab_df.columns and c != lab_time_col else c
        for c in rt_cols_to_check
    ]

    rt_cols_in_merged = [c for c in rt_cols_in_merged if c in merged_df.columns]

    if rt_cols_in_merged:
        merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    try:
        merged_df.to_excel(args.output, index=False)
        print(f"Data successfully aligned and saved to {args.output}")
    except Exception as e:
        print(f"Error saving output: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
