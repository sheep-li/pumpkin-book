import argparse
import pandas as pd
import numpy as np
import sys

def detect_time_column(df):
    """
    Detect the time column in a dataframe.
    """
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check for common names
    keywords = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        col_lower = str(col).lower()
        if any(kw in col_lower for kw in keywords):
            # Try to convert to datetime to confirm
            try:
                pd.to_datetime(df[col].iloc[:10])
                return col
            except Exception:
                pass

    # Fallback: try parsing the first 10 rows of any column that is not strictly numeric
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            try:
                pd.to_datetime(df[col].iloc[:10])
                return col
            except Exception:
                pass

    return None

def align_data(lab_file, rt_file, output_file):
    try:
        lab_df = pd.read_excel(lab_file)
        rt_df = pd.read_excel(rt_file)
    except Exception as e:
        print(f"Error reading files: {e}")
        sys.exit(1)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    if not lab_time_col:
        print("Could not detect time column in laboratory data.")
        sys.exit(1)
    if not rt_time_col:
        print("Could not detect time column in real-time data.")
        sys.exit(1)

    print(f"Using '{lab_time_col}' as time column for laboratory data.")
    print(f"Using '{rt_time_col}' as time column for real-time data.")

    # Convert to datetime and drop NaT
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col], errors='coerce')
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col], errors='coerce')

    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort by time
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Perform merge_asof
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Drop unmatched rows
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]

    # ensure columns actually exist before dropna
    rt_cols_in_merged = [c for c in rt_cols_in_merged if c in merged_df.columns]

    if rt_cols_in_merged:
        merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    try:
        merged_df.to_excel(output_file, index=False)
        print(f"Successfully aligned data and saved to {output_file}")
    except Exception as e:
        print(f"Error saving output file: {e}")
        sys.exit(1)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data for soft sensing.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data .xlsx file")
    parser.add_argument("rt_data_file", help="Path to the real-time data .xlsx file")
    parser.add_argument("-o", "--output", dest="output_file", required=True, help="Path to the output .xlsx file")

    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.output_file)
