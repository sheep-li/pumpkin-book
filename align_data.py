import argparse
import pandas as pd
import numpy as np

def detect_time_column(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_datetime64_any_dtype(df[col]):
            continue

        col_lower = str(col).lower()
        if any(keyword in col_lower for keyword in ['time', 'date', 'timestamp', '时间', '日期']):
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except Exception:
                pass

    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            df[col] = pd.to_datetime(df[col])
            return col
        except Exception:
            pass

    raise ValueError("Could not detect time column")

def align_data(lab_file, rt_file, output_file):
    print(f"Reading {lab_file}...")
    lab_df = pd.read_excel(lab_file)
    print(f"Reading {rt_file}...")
    rt_df = pd.read_excel(rt_file)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    print(f"Detected time column for laboratory data: {lab_time_col}")
    print(f"Detected time column for real-time data: {rt_time_col}")

    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    print("Aligning data using backward merge_asof...")
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]

    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    print(f"Saving aligned data to {output_file}...")
    merged_df.to_excel(output_file, index=False)
    print("Data alignment complete.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data using timestamps.")
    parser.add_argument('lab_data_file', help="Path to the laboratory data .xlsx file")
    parser.add_argument('rt_data_file', help="Path to the real-time data .xlsx file")
    parser.add_argument('-o', '--output', required=True, help="Path for the output .xlsx file")

    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.output)
