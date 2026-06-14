import pandas as pd
import argparse
import sys

def detect_time_col(df):
    # 1. Check if any column is already datetime type
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check for common header names
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        col_lower = str(col).lower()
        if any(name in col_lower for name in common_names):
            return col

    # 3. Try parsing first 10 rows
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
    print(f"Reading {lab_file}...")
    lab_df = pd.read_excel(lab_file)
    print(f"Reading {rt_file}...")
    rt_df = pd.read_excel(rt_file)

    lab_time_col = detect_time_col(lab_df)
    rt_time_col = detect_time_col(rt_df)

    if not lab_time_col:
        print("Error: Could not detect time column in laboratory data.")
        sys.exit(1)
    if not rt_time_col:
        print("Error: Could not detect time column in real-time data.")
        sys.exit(1)

    print(f"Detected laboratory time column: '{lab_time_col}'")
    print(f"Detected real-time time column: '{rt_time_col}'")

    # Convert to datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Drop rows with NaT in time columns
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort by time column
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Perform merge_asof
    # laboratory data is left, real-time data is right.
    # direction='backward'
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Identify real-time columns in the merged dataframe to check for matches
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]
    rt_cols_in_merged = []
    for c in rt_cols_to_check:
        if c in lab_df.columns and c != lab_time_col:
            rt_cols_in_merged.append(c + '_rt')
        else:
            rt_cols_in_merged.append(c)

    # Drop rows where all real-time columns are missing (i.e. unmatched)
    if rt_cols_in_merged:
        merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    print(f"Saving merged data to {output_file}...")
    merged_df.to_excel(output_file, index=False)
    print("Done!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing.")
    parser.add_argument("lab_data", help="Path to the laboratory data .xlsx file")
    parser.add_argument("rt_data", help="Path to the real-time data .xlsx file")
    parser.add_argument("-o", "--output", help="Path to the output .xlsx file", default="aligned_data.xlsx")

    args = parser.parse_args()
    align_data(args.lab_data, args.rt_data, args.output)
