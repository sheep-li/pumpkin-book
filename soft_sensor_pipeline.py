import argparse
import pandas as pd
import numpy as np

def detect_time_column(df, filename):
    common_headers = ['time', 'date', 'timestamp', 'datetime']

    # 1. Check for common headers
    for col in df.columns:
        if str(col).lower() in common_headers:
            return col

    # 2. Try parsing the first 10 rows
    # Explicitly exclude numeric types to prevent incorrectly parsing simple integers
    potential_cols = df.select_dtypes(exclude=[np.number]).columns
    for col in potential_cols:
        try:
            pd.to_datetime(df[col].head(10), errors='raise')
            return col
        except Exception:
            continue

    # 3. Fallback: check all columns
    for col in df.columns:
        try:
            pd.to_datetime(df[col].head(10), errors='raise')
            return col
        except Exception:
            continue

    raise ValueError(f"Could not automatically detect time column in {filename}")

def main():
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data for soft sensing.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data file (.xlsx)")
    parser.add_argument("rt_data_file", help="Path to the real-time data file (.xlsx)")
    parser.add_argument("-o", "--output_file", required=True, help="Path to the output file (.xlsx)")
    args = parser.parse_args()

    print(f"Loading {args.lab_data_file}...")
    lab_df = pd.read_excel(args.lab_data_file)
    print(f"Loading {args.rt_data_file}...")
    rt_df = pd.read_excel(args.rt_data_file)

    lab_time_col = detect_time_column(lab_df, args.lab_data_file)
    rt_time_col = detect_time_column(rt_df, args.rt_data_file)
    print(f"Detected lab time column: '{lab_time_col}'")
    print(f"Detected real-time time column: '{rt_time_col}'")

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Drop NaNs in time columns
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort dataframes by time column
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    print("Aligning data using merge_asof...")
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    # rt_cols_to_check includes all real-time data columns except the time column
    rt_cols_to_check = [col for col in rt_df.columns if col != rt_time_col]

    actual_rt_cols = []
    for col in rt_cols_to_check:
        if col in merged_df.columns:
            actual_rt_cols.append(col)
        elif f"{col}_y" in merged_df.columns:
            actual_rt_cols.append(f"{col}_y")

    if actual_rt_cols:
        merged_df = merged_df.dropna(subset=actual_rt_cols, how='all').reset_index(drop=True)

    print(f"Saving aligned data to {args.output_file}...")
    merged_df.to_excel(args.output_file, index=False)
    print("Data alignment complete.")

if __name__ == "__main__":
    main()
