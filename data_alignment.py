import argparse
import pandas as pd
import numpy as np

def find_time_column(df):
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # Try parsing first 10 rows
    for col in df.columns:
        if df[col].dtype in [np.float64, np.int64]:
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except:
            continue

    raise ValueError("Could not automatically detect time column.")

def align_data(lab_file, rt_file, output_file):
    print(f"Reading laboratory data from {lab_file}...")
    lab_df = pd.read_excel(lab_file)
    print(f"Reading real-time data from {rt_file}...")
    rt_df = pd.read_excel(rt_file)

    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    print(f"Detected time column for laboratory data: '{lab_time_col}'")
    print(f"Detected time column for real-time data: '{rt_time_col}'")

    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    print("Aligning data using merge_asof...")
    # Keep left_on and right_on specific to prevent overwrite
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # After merging, find added _rt columns and original real-time columns
    rt_cols_to_check = [c for c in merged_df.columns if c.endswith('_rt')]
    for c in rt_df.columns:
        if c != rt_time_col and c not in merged_df.columns:
            if c + '_rt' in merged_df.columns:
                pass
        elif c != rt_time_col and c in merged_df.columns and c not in lab_df.columns:
            rt_cols_to_check.append(c)

    print(f"Checking for unaligned rows based on columns: {rt_cols_to_check}")

    # Selectively remove rows where no match was found in real-time data
    if rt_cols_to_check:
        merged_df = merged_df.dropna(subset=rt_cols_to_check, how='all').reset_index(drop=True)

    print(f"Saving aligned data to {output_file}...")
    merged_df.to_excel(output_file, index=False)
    print("Data alignment complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data for soft sensing.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data .xlsx file.")
    parser.add_argument("rt_data_file", help="Path to the real-time data .xlsx file.")
    parser.add_argument("-o", "--output", dest="output_file", required=True, help="Path for the output .xlsx file.")

    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.output_file)
