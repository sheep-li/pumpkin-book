import argparse
import pandas as pd
import numpy as np

def detect_time_column(df):
    common_headers = ['time', 'date', 'timestamp', '时间', '日期']

    # 1. Check common headers
    for col in df.columns:
        if str(col).lower() in common_headers:
            return col

    # 2. Try parsing first 10 rows
    for col in df.columns:
        # Exclude explicitly numeric types to prevent parsing integers as dates (e.g. 1, 2, 3)
        if pd.api.types.is_numeric_dtype(df[col]):
            continue

        try:
            # try to parse the first up to 10 rows
            sample = df[col].dropna().head(10)
            if len(sample) == 0:
                continue
            pd.to_datetime(sample)
            return col
        except Exception:
            pass

    raise ValueError("Could not auto-detect time column in the dataframe.")

def main():
    parser = argparse.ArgumentParser(description="Data alignment program for soft sensing.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data file (Excel format).")
    parser.add_argument("rt_data_file", help="Path to the real-time data file (Excel format).")
    parser.add_argument("-o", "--output", default="output.xlsx", help="Path to the output file (Excel format).")

    args = parser.parse_args()
    print(f"Loading files...")

    try:
        lab_df = pd.read_excel(args.lab_data_file)
        rt_df = pd.read_excel(args.rt_data_file)
    except Exception as e:
        print(f"Error loading Excel files: {e}")
        return

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    print(f"Detected lab time column: {lab_time_col}")
    print(f"Detected rt time column: {rt_time_col}")

    # Drop NaNs in time columns
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # parse to datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort dataframes by time column (required for merge_asof)
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    print("Merging data...")
    # Merge using lab_df as the base (left)
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Remove unmerged rows
    # Columns from rt_df in the merged dataframe will either have their original name
    # or the '_rt' suffix if there was a collision.
    rt_cols_to_check = []
    for col in rt_df.columns:
        if col == rt_time_col:
            continue
        if col in lab_df.columns:
            rt_cols_to_check.append(col + '_rt')
        else:
            rt_cols_to_check.append(col)

    if rt_cols_to_check:
        merged_df = merged_df.dropna(subset=rt_cols_to_check, how='all').reset_index(drop=True)

    print(f"Saving merged data to {args.output}...")
    merged_df.to_excel(args.output, index=False)
    print("Done!")

if __name__ == "__main__":
    main()
