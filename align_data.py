import argparse
import pandas as pd
import numpy as np

def detect_time_column(df):
    """Detects the time column in a DataFrame."""
    # 1. Check if there's any column that is already datetime
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check for common headers
    common_headers = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if any(header in str(col).lower() for header in common_headers):
            # Try to convert to datetime to make sure
            try:
                pd.to_datetime(df[col].head(10))
                return col
            except:
                pass

    # 3. Fallback: Parse the first 10 rows using pd.to_datetime (excluding numeric columns beforehand)
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except:
            pass

    raise ValueError("Could not automatically detect the time column.")

def align_data(lab_file, rt_file, output_file):
    print(f"Loading lab data from {lab_file}...")
    lab_df = pd.read_excel(lab_file)

    print(f"Loading real-time data from {rt_file}...")
    rt_df = pd.read_excel(rt_file)

    # Detect time columns
    lab_time_col = detect_time_column(lab_df)
    print(f"Detected time column in lab data: '{lab_time_col}'")

    rt_time_col = detect_time_column(rt_df)
    print(f"Detected time column in real-time data: '{rt_time_col}'")

    # Convert time columns to datetime if they aren't already
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Drop rows with missing time values (NaT)
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort dataframes by time column (required for merge_asof)
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    print("Aligning data...")
    # Perform merge_asof
    # Lab data is the left dataframe (base) because it has sparse target measurements
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Drop unmatched rows (rows where all real-time variables are missing after alignment)
    # Identify which columns came from the right dataframe
    # suffixes=('', '_rt') means rt_df columns might have '_rt' if they overlap, or keep their original name if not.
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]

    # Only drop rows where ALL rt features are missing.
    # Use how='all' to avoid dropping rows with legitimate missing values in just some columns.
    if rt_cols_in_merged:
        # Before dropping, check which rt_cols_in_merged actually exist in merged_df
        rt_cols_in_merged = [c for c in rt_cols_in_merged if c in merged_df.columns]
        merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    print(f"Saving aligned data to {output_file}...")
    merged_df.to_excel(output_file, index=False)
    print("Done!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing tasks.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data Excel file")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file")
    parser.add_argument("-o", "--output", dest="output_file", required=True, help="Path to the output Excel file")

    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.output_file)
