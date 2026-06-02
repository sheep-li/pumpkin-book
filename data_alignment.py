import argparse
import pandas as pd
import numpy as np

def detect_time_column(df):
    """
    Detect time column in the dataframe.
    """
    common_headers = ['time', 'date', 'timestamp', '时间', '日期']

    # Check column names first
    for col in df.columns:
        if str(col).lower() in common_headers:
            return col

    # Try parsing first 10 rows
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue # skip purely numeric columns
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except Exception:
            pass

    raise ValueError("Could not auto-detect time column.")

def align_data(lab_file, rt_file, output_file):
    # Load data
    lab_df = pd.read_excel(lab_file)
    rt_df = pd.read_excel(rt_file)

    # Detect time columns
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    # Convert to datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Drop rows with missing time values (NaT)
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort by time column
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Merge using merge_asof
    # For soft sensing data alignment, laboratory data is used as the base
    # (left dataframe) and real-time data is matched backwards
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Check post-merge columns to drop unmatched rows
    rt_cols_to_check = rt_df.columns
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]
    # Remove the time column itself from the subset checking
    rt_cols_in_merged = [c for c in rt_cols_in_merged if c != rt_time_col and c != rt_time_col + '_rt' and c in merged_df.columns]

    # Drop unmatched rows (if all non-time columns of rt_data are missing)
    if rt_cols_in_merged:
        merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    # Save to Excel
    merged_df.to_excel(output_file, index=False)
    print(f"Data aligned successfully. Output saved to: {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data for soft sensing tasks.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data .xlsx file")
    parser.add_argument("rt_data_file", help="Path to the real-time data .xlsx file")
    parser.add_argument("-o", "--output", dest="output_file", required=True, help="Path for the aligned output .xlsx file")

    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.output_file)
