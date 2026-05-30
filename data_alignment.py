import argparse
import pandas as pd
import numpy as np

def detect_time_column(df):
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # Try parsing first 10 rows
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            try:
                pd.to_datetime(df[col].head(10))
                return col
            except (ValueError, TypeError):
                continue
    return None

def align_data(lab_path, rt_path, output_path):
    print(f"Loading laboratory data from {lab_path}...")
    lab_df = pd.read_excel(lab_path)
    print(f"Loading real-time data from {rt_path}...")
    rt_df = pd.read_excel(rt_path)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    if not lab_time_col:
        raise ValueError("Could not detect time column in laboratory data.")
    if not rt_time_col:
        raise ValueError("Could not detect time column in real-time data.")

    print(f"Detected lab time column: {lab_time_col}")
    print(f"Detected real-time time column: {rt_time_col}")

    # Convert to datetime and handle missing times
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(by=lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(by=rt_time_col)

    print("Aligning data...")
    # pandas.merge_asof
    merged_df = pd.merge_asof(
        lab_df, rt_df,
        left_on=lab_time_col, right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Identify rt columns to check for dropping unmatched rows
    rt_cols_to_check = [col for col in rt_df.columns if col != rt_time_col]
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]

    if rt_cols_in_merged:
        merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    print(f"Saving aligned data to {output_path}...")
    merged_df.to_excel(output_path, index=False)
    print("Alignment complete.")

def main():
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data for soft sensing.")
    parser.add_argument("lab_data_file", help="Path to laboratory data Excel file")
    parser.add_argument("rt_data_file", help="Path to real-time data Excel file")
    parser.add_argument("-o", "--output", default="aligned_output.xlsx", help="Path to save output Excel file")

    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.output)

if __name__ == "__main__":
    main()
