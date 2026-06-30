import argparse
import pandas as pd
import numpy as np

def detect_time_column(df):
    """
    Detect the time column in a dataframe.
    Checks for datetime64 dtype or common substrings like 'time', 'date', 'timestamp', '时间', '日期'.
    """
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    common_headers = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if any(h in str(col).lower() for h in common_headers):
            try:
                # Try parsing the first 10 rows to verify it's a datetime
                pd.to_datetime(df[col].head(10))
                return col
            except Exception:
                continue

    # Try parsing all non-numeric columns
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            try:
                pd.to_datetime(df[col].head(10))
                return col
            except Exception:
                continue

    return None

def align_data(lab_file, rt_file, output_file):
    print(f"Loading lab data from {lab_file}...")
    lab_df = pd.read_excel(lab_file)

    print(f"Loading real-time data from {rt_file}...")
    rt_df = pd.read_excel(rt_file)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    if not lab_time_col:
        raise ValueError("Could not detect time column in lab data.")
    if not rt_time_col:
        raise ValueError("Could not detect time column in real-time data.")

    print(f"Detected lab time column: {lab_time_col}")
    print(f"Detected real-time time column: {rt_time_col}")

    # Convert to datetime if not already
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Drop rows with missing timestamps
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort dataframes by time
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Identify non-time columns in real-time data to check for unmatched rows later
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]

    # Merge using merge_asof
    print("Aligning data using pandas.merge_asof with direction='backward'...")
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Calculate what the real-time columns are named in the merged df to drop unmatched rows
    rt_cols_in_merged = [
        c + '_rt' if c in lab_df.columns and c != lab_time_col else c
        for c in rt_cols_to_check
    ]

    # Drop unmatched rows
    original_len = len(merged_df)
    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')
    print(f"Dropped {original_len - len(merged_df)} unmatched rows.")

    # Clean up column names if needed, but suffixes are helpful for overlapping columns
    # We can drop the rt_time_col if it was added with a suffix or renamed
    rt_time_col_merged = rt_time_col + '_rt' if rt_time_col in lab_df.columns and rt_time_col != lab_time_col else rt_time_col
    if rt_time_col_merged in merged_df.columns and rt_time_col_merged != lab_time_col:
        merged_df = merged_df.drop(columns=[rt_time_col_merged])

    print(f"Saving aligned data to {output_file}...")
    merged_df.to_excel(output_file, index=False)
    print("Done!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data .xlsx file")
    parser.add_argument("rt_data_file", help="Path to the real-time data .xlsx file")
    parser.add_argument("-o", "--output", dest="output_file", default="aligned_data.xlsx", help="Path to the output .xlsx file")

    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.output_file)
