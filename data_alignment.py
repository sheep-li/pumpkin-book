import argparse
import pandas as pd
import numpy as np

def detect_time_column(df):
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    # 1. Check for common column names (case-insensitive match)
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # 2. Try parsing the first 10 rows for non-numeric columns
    # Exclude numeric columns to avoid treating simple numbers as timestamps
    non_numeric_cols = df.select_dtypes(exclude=[np.number]).columns
    for col in non_numeric_cols:
        try:
            sample = df[col].dropna().head(10)
            if not sample.empty:
                pd.to_datetime(sample)
                return col
        except (ValueError, TypeError):
            continue

    raise ValueError("Could not automatically detect a time column. Please ensure one exists and contains valid datetime data.")

def align_data(lab_file, rt_file, output_file):
    print(f"Reading lab data from {lab_file}...")
    lab_df = pd.read_excel(lab_file)
    print(f"Reading real-time data from {rt_file}...")
    rt_df = pd.read_excel(rt_file)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    print(f"Detected lab time column: {lab_time_col}")
    print(f"Detected real-time time column: {rt_time_col}")

    # Convert to datetime and drop missing times
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(by=lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(by=rt_time_col)

    # Identify real-time columns to check for unmatched drops later
    rt_cols_original = [c for c in rt_df.columns if c != rt_time_col]

    print("Aligning data using merge_asof (backward)...")
    aligned_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Determine which real-time columns ended up in the merged dataframe
    # If the time column names were different, rt_time_col might be present as well.
    rt_cols_to_check = []
    for col in rt_cols_original:
        if col in aligned_df.columns:
            rt_cols_to_check.append(col)
        elif f"{col}_rt" in aligned_df.columns:
            rt_cols_to_check.append(f"{col}_rt")

    # Drop rows where NO real-time data was matched at all
    if len(rt_cols_to_check) > 0:
        initial_len = len(aligned_df)
        aligned_df = aligned_df.dropna(subset=rt_cols_to_check, how='all')
        dropped_len = initial_len - len(aligned_df)
        if dropped_len > 0:
            print(f"Dropped {dropped_len} rows that had no matching real-time data.")

    print(f"Exporting aligned data to {output_file}...")
    aligned_df.to_excel(output_file, index=False)
    print("Done!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data for soft sensing tasks.")
    parser.add_argument("lab_data", help="Path to the laboratory data Excel file (.xlsx).")
    parser.add_argument("rt_data", help="Path to the real-time data Excel file (.xlsx).")
    parser.add_argument("-o", "--output", default="aligned_data.xlsx", help="Path to the output Excel file.")

    args = parser.parse_args()

    try:
        align_data(args.lab_data, args.rt_data, args.output)
    except Exception as e:
        print(f"Error: {e}")
