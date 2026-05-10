import argparse
import pandas as pd
import numpy as np

def detect_time_column(df):
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    # 1. Check by name
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # 2. Heuristic check: attempt pd.to_datetime on non-numeric columns for the first 10 rows
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            try:
                # Try parsing first 10 rows
                sample = df[col].dropna().head(10)
                if not sample.empty:
                    pd.to_datetime(sample)
                    return col
            except Exception:
                pass

    raise ValueError("Could not automatically detect a time column. Please ensure it has a common name or contains valid datetime strings.")

def align_data(lab_file, rt_file, output_file):
    # Read files
    try:
        lab_df = pd.read_excel(lab_file)
        rt_df = pd.read_excel(rt_file)
    except Exception as e:
        print(f"Error reading files: {e}")
        return

    # Detect time columns
    try:
        lab_time_col = detect_time_column(lab_df)
        rt_time_col = detect_time_column(rt_df)
    except ValueError as e:
        print(f"Error: {e}")
        return

    print(f"Detected laboratory data time column: {lab_time_col}")
    print(f"Detected real-time data time column: {rt_time_col}")

    # Drop missing times and sort
    lab_df = lab_df.dropna(subset=[lab_time_col]).copy()
    rt_df = rt_df.dropna(subset=[rt_time_col]).copy()

    # Convert to datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Perform merge_asof with direction='backward'
    aligned_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # If time columns had identical names, merge_asof uses left_on column name
    # We drop any completely unmatched right side rows
    rt_cols_to_check = [col for col in rt_df.columns if col != rt_time_col]
    # In aligned_df, the columns from rt_df will have '_rt' suffix if they overlap with lab_df,
    # except right_on column if right_on != left_on. If right_on == left_on, the single column remains.
    aligned_rt_cols = []
    for col in rt_cols_to_check:
        if col in lab_df.columns:
            aligned_rt_cols.append(col + '_rt')
        else:
            aligned_rt_cols.append(col)

    # Clean up right time col if they are different (to avoid redundancy, or we can keep it)
    # The memory says "if the laboratory and real-time time columns have identical names, merge_asof unifies them without a suffix, so the subset logic must specifically exclude the suffixed time column name to prevent KeyErrors."

    # Actually just dropna on rt features
    if aligned_rt_cols:
        aligned_df = aligned_df.dropna(subset=aligned_rt_cols, how='all')

    # Save to output
    try:
        aligned_df.to_excel(output_file, index=False)
        print(f"Successfully aligned data and saved to {output_file}")
    except Exception as e:
        print(f"Error saving output file: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data Excel file (.xlsx)")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file (.xlsx)")
    parser.add_argument("-o", "--output", required=True, help="Path for the output aligned Excel file (.xlsx)")

    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.output)
