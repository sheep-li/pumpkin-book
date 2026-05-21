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
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except:
            pass

    raise ValueError("Could not auto-detect time column.")

def align_data(lab_path, rt_path, output_path):
    print(f"Reading lab data from {lab_path}...")
    lab_df = pd.read_excel(lab_path)

    print(f"Reading real-time data from {rt_path}...")
    rt_df = pd.read_excel(rt_path)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    print(f"Detected lab time column: {lab_time_col}")
    print(f"Detected real-time time column: {rt_time_col}")

    # Ensure time columns are datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Drop rows with NaT in time column
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort by time
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    print("Aligning data...")
    # merge_asof requires left_on and right_on
    aligned_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Drop unmatched rows dynamically by checking real-time columns
    rt_cols_to_check = [col for col in rt_df.columns if col != rt_time_col]
    # Update names considering potential suffixes added by merge_asof if column names overlap
    final_rt_cols = []
    for col in rt_cols_to_check:
        if col in lab_df.columns and col != lab_time_col:
            final_rt_cols.append(col + '_rt')
        else:
            final_rt_cols.append(col)

    if len(final_rt_cols) > 0:
        aligned_df = aligned_df.dropna(subset=final_rt_cols, how='all')

    print(f"Saving aligned data to {output_path}...")
    aligned_df.to_excel(output_path, index=False)
    print("Done!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data for soft sensing.")
    parser.add_argument("lab_data", help="Path to the laboratory data Excel file (.xlsx)")
    parser.add_argument("rt_data", help="Path to the real-time data Excel file (.xlsx)")
    parser.add_argument("-o", "--output", help="Path to save the output aligned data (.xlsx)", required=True)

    args = parser.parse_args()

    try:
        align_data(args.lab_data, args.rt_data, args.output)
    except Exception as e:
        print(f"Error: {e}")
        exit(1)
