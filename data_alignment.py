import pandas as pd
import argparse
import sys
import os

def detect_time_column(df, file_name):
    """
    Detect the time column in a dataframe by checking common headers or parsing the first few rows.
    """
    common_headers = ['time', 'date', 'timestamp', '时间', '日期']

    # 1. Check for common headers (case-insensitive)
    for col in df.columns:
        if str(col).lower() in common_headers:
            return col

    # 2. Try parsing the first 10 rows using pd.to_datetime (excluding numeric types)
    for col in df.columns:
        # Skip purely numeric columns like integers to avoid parsing '1', '2' as dates
        if pd.api.types.is_numeric_dtype(df[col]):
            continue

        try:
            sample = df[col].head(10).dropna()
            if len(sample) == 0:
                continue
            pd.to_datetime(sample)
            return col
        except Exception:
            continue

    raise ValueError(f"Could not automatically detect a time column in {file_name}. "
                     f"Please ensure it contains a column with a name like 'time', 'date', etc.")

def main():
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data using backward merge.")
    parser.add_argument("lab_data", help="Path to the laboratory data Excel file (base data with sparse measurements)")
    parser.add_argument("rt_data", help="Path to the real-time data Excel file (frequent data)")
    parser.add_argument("-o", "--output", default="aligned_data.xlsx", help="Path to the output Excel file")

    args = parser.parse_args()

    if not os.path.exists(args.lab_data):
        print(f"Error: Laboratory data file '{args.lab_data}' does not exist.")
        sys.exit(1)

    if not os.path.exists(args.rt_data):
        print(f"Error: Real-time data file '{args.rt_data}' does not exist.")
        sys.exit(1)

    print(f"Loading {args.lab_data}...")
    df_lab = pd.read_excel(args.lab_data)

    print(f"Loading {args.rt_data}...")
    df_rt = pd.read_excel(args.rt_data)

    # Detect time columns
    lab_time_col = detect_time_column(df_lab, args.lab_data)
    rt_time_col = detect_time_column(df_rt, args.rt_data)

    print(f"Detected laboratory time column: '{lab_time_col}'")
    print(f"Detected real-time time column: '{rt_time_col}'")

    # Ensure they are datetime
    df_lab[lab_time_col] = pd.to_datetime(df_lab[lab_time_col], errors='coerce')
    df_rt[rt_time_col] = pd.to_datetime(df_rt[rt_time_col], errors='coerce')

    # Drop rows with missing time values (NaT)
    original_lab_len = len(df_lab)
    df_lab.dropna(subset=[lab_time_col], inplace=True)
    if len(df_lab) < original_lab_len:
        print(f"Dropped {original_lab_len - len(df_lab)} rows from laboratory data due to missing time values.")

    original_rt_len = len(df_rt)
    df_rt.dropna(subset=[rt_time_col], inplace=True)
    if len(df_rt) < original_rt_len:
        print(f"Dropped {original_rt_len - len(df_rt)} rows from real-time data due to missing time values.")

    # Sort the dataframes by the time column (required for merge_asof)
    df_lab.sort_values(by=lab_time_col, inplace=True)
    df_rt.sort_values(by=rt_time_col, inplace=True)

    # Perform backward merge_asof
    # Laboratory data is the base (left) because it contains sparse target measurements
    print("Aligning data...")
    merged_df = pd.merge_asof(
        df_lab,
        df_rt,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Drop rows where real-time data couldn't be matched (if necessary)
    # If the real-time columns are all NaN for a lab row, it means no previous RT data existed
    rt_cols_to_check = [col for col in df_rt.columns if col != rt_time_col]
    # If identical time column names, merge_asof unifies them, so we must check if suffix was added
    rt_cols_in_merged = [col + '_rt' if col in df_lab.columns and col != rt_time_col else col for col in rt_cols_to_check]
    rt_cols_in_merged = [col for col in rt_cols_in_merged if col in merged_df.columns]

    if len(rt_cols_in_merged) > 0:
        original_merged_len = len(merged_df)
        merged_df.dropna(subset=rt_cols_in_merged, how='all', inplace=True)
        if len(merged_df) < original_merged_len:
            print(f"Dropped {original_merged_len - len(merged_df)} rows where real-time data could not be matched.")

    print(f"Saving aligned data to {args.output}...")
    merged_df.to_excel(args.output, index=False)
    print("Done!")

if __name__ == '__main__':
    main()
