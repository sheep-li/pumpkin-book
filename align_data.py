import argparse
import pandas as pd
import numpy as np

def detect_time_column(df, name=""):
    """
    Automatically detects the time column in a DataFrame.
    Checks for:
    1. datetime64 dtype
    2. Common headers as substrings
    3. Parsing the first 10 rows
    """
    # 1. Check for datetime64 dtype
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check for common headers
    common_headers = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if any(h in str(col).lower() for h in common_headers):
            try:
                pd.to_datetime(df[col])
                return col
            except Exception:
                pass

    # 3. Try parsing first 10 rows, excluding numeric types beforehand
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            try:
                # Attempt to parse first 10 values
                sample = df[col].dropna().head(10)
                if len(sample) > 0:
                    pd.to_datetime(sample)
                    return col
            except Exception:
                pass

    raise ValueError(f"Could not automatically detect a time column in the {name} data. Please check your data format.")

def main():
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data based on timestamps.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data .xlsx file")
    parser.add_argument("rt_data_file", help="Path to the real-time data .xlsx file")
    parser.add_argument("-o", "--output", required=True, help="Path for the output .xlsx file")
    args = parser.parse_args()

    print(f"Loading laboratory data from {args.lab_data_file}...")
    lab_df = pd.read_excel(args.lab_data_file)
    print(f"Loading real-time data from {args.rt_data_file}...")
    rt_df = pd.read_excel(args.rt_data_file)

    # Detect time columns
    lab_time_col = detect_time_column(lab_df, "laboratory")
    rt_time_col = detect_time_column(rt_df, "real-time")

    print(f"Detected laboratory time column: '{lab_time_col}'")
    print(f"Detected real-time time column: '{rt_time_col}'")

    # Convert time columns to datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Drop NaT
    lab_initial_len = len(lab_df)
    rt_initial_len = len(rt_df)
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    if len(lab_df) < lab_initial_len:
        print(f"Dropped {lab_initial_len - len(lab_df)} rows from laboratory data due to missing time values.")
    if len(rt_df) < rt_initial_len:
        print(f"Dropped {rt_initial_len - len(rt_df)} rows from real-time data due to missing time values.")

    # Sort dataframes by time column (required for merge_asof)
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    print("Aligning data...")
    # Perform merge_asof
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Resolve post-merge real-time column names
    rt_cols_to_check = [col for col in rt_df.columns if col != rt_time_col]
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]

    # Drop rows where real-time data failed to match (i.e. all real-time columns are NaN)
    # Using subset=rt_cols_in_merged
    valid_rt_cols = [c for c in rt_cols_in_merged if c in merged_df.columns]

    if valid_rt_cols:
        initial_merged_len = len(merged_df)
        merged_df = merged_df.dropna(subset=valid_rt_cols, how='all')
        if len(merged_df) < initial_merged_len:
            print(f"Dropped {initial_merged_len - len(merged_df)} rows where real-time data failed to match.")

    print(f"Saving aligned data to {args.output}...")
    merged_df.to_excel(args.output, index=False)
    print("Done!")

if __name__ == "__main__":
    main()
