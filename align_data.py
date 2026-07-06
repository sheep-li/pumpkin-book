import argparse
import pandas as pd
import numpy as np

def find_time_column(df):
    """Automatically detect the time column in a dataframe."""
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check by name
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if any(name in str(col).lower() for name in common_names):
            # Attempt to convert
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except Exception:
                pass

    # Parse first 10 rows
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            df[col] = pd.to_datetime(df[col])
            return col
        except Exception:
            pass

    raise ValueError("Could not automatically detect a time column.")

def main():
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing tasks.")
    parser.add_argument('lab_data', type=str, help="Path to laboratory data file (.xlsx)")
    parser.add_argument('rt_data', type=str, help="Path to real-time data file (.xlsx)")
    parser.add_argument('-o', '--output', type=str, required=True, help="Path to output file (.xlsx)")

    args = parser.parse_args()

    print(f"Reading lab data from {args.lab_data}...")
    lab_df = pd.read_excel(args.lab_data)

    print(f"Reading real-time data from {args.rt_data}...")
    rt_df = pd.read_excel(args.rt_data)

    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    print(f"Detected lab time column: {lab_time_col}")
    print(f"Detected real-time time column: {rt_time_col}")

    # Drop rows with missing time values (NaT)
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort dataframes by time column to prevent ValueErrors in merge_asof
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Keep track of real-time columns to check for unmatched rows later
    rt_cols_to_check = [col for col in rt_df.columns if col != rt_time_col]

    # Merge using pandas.merge_asof with direction='backward'
    print("Aligning data...")
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Determine the post-merge column names for real-time data to handle suffixes
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]

    # Drop rows where NO real-time data was matched (all real-time columns are NaN)
    # This preserves legitimate missing values in the real-time data as long as something matched
    if rt_cols_in_merged:
        merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    print(f"Saving aligned data to {args.output}...")
    merged_df.to_excel(args.output, index=False)
    print("Done!")

if __name__ == "__main__":
    main()