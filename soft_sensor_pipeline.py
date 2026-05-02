import argparse
import pandas as pd
import numpy as np

def find_time_column(df):
    """
    Attempts to identify the time column in a dataframe.
    Looks for common names like 'time', 'date', 'timestamp'.
    If not found, tries to parse the first 10 rows.
    """
    common_names = ['time', 'date', 'timestamp', 'datetime', 't']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # Try parsing first 10 rows
    for col in df.columns:
        # Avoid checking obviously numeric columns
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except:
            continue

    raise ValueError("Could not automatically determine the time column.")

def align_data(lab_file, rt_file, output_file):
    print(f"Loading laboratory data from {lab_file}...")
    lab_df = pd.read_excel(lab_file)
    print(f"Loading real-time data from {rt_file}...")
    rt_df = pd.read_excel(rt_file)

    # Detect time columns
    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    print(f"Detected laboratory time column: '{lab_time_col}'")
    print(f"Detected real-time time column: '{rt_time_col}'")

    # Drop rows where time is missing
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Convert to datetime to ensure correct matching
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort dataframes by time, required by merge_asof
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # We need to drop columns from real-time data that have the same name as lab data (except time)
    # Or use suffixes. Let's use suffixes to be safe and identify them later

    print("Aligning data using backward search...")
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Identify real-time columns to check if a match was actually found
    # (merge_asof will fill with NaN if no backward match is found within tolerance, or if before all rt data)
    rt_cols = [c for c in rt_df.columns if c != rt_time_col]
    rt_cols_to_check = [c + '_rt' if c in lab_df.columns else c for c in rt_cols]

    # Drop rows where NO real-time data was matched at all
    if rt_cols_to_check:
        merged_df = merged_df.dropna(subset=rt_cols_to_check, how='all').reset_index(drop=True)

    print(f"Saving aligned data to {output_file}...")
    merged_df.to_excel(output_file, index=False)
    print("Done!")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data for soft sensing.")
    parser.add_argument("lab_file", help="Path to the laboratory data Excel file (.xlsx)")
    parser.add_argument("rt_file", help="Path to the real-time data Excel file (.xlsx)")
    parser.add_argument("-o", "--output", dest="output_file", default="aligned_data.xlsx", help="Path to save the aligned output Excel file")

    args = parser.parse_args()
    align_data(args.lab_file, args.rt_file, args.output_file)
