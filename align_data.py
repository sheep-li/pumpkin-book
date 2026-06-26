import argparse
import pandas as pd
import numpy as np

def detect_time_col(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if any(name in str(col).lower() for name in common_names):
            return col
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            try:
                pd.to_datetime(df[col].head(10))
                return col
            except Exception:
                pass
    raise ValueError("Could not automatically detect time column.")

def align_data(lab_file, rt_file, output_file):
    print(f"Reading lab file: {lab_file}")
    lab_df = pd.read_excel(lab_file)
    print(f"Reading real-time file: {rt_file}")
    rt_df = pd.read_excel(rt_file)

    lab_time_col = detect_time_col(lab_df)
    rt_time_col = detect_time_col(rt_df)
    print(f"Detected time columns - Lab: '{lab_time_col}', RT: '{rt_time_col}'")

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Use merge_asof
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    rt_cols_to_check = [col for col in rt_df.columns if col != rt_time_col]

    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]

    # Drop rows where all real-time columns are NaN (meaning no match was found)
    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    merged_df.to_excel(output_file, index=False)
    print(f"Data alignment complete. Output saved to: {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data using pandas.merge_asof")
    parser.add_argument("lab_data_file", help="Path to the laboratory data .xlsx file")
    parser.add_argument("rt_data_file", help="Path to the real-time data .xlsx file")
    parser.add_argument("-o", "--output", default="aligned_output.xlsx", help="Path for the output .xlsx file")
    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.output)
