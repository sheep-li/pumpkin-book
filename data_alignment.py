import argparse
import pandas as pd
import numpy as np

def find_time_column(df):
    """Attempt to auto-detect the time column."""
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # Try parsing the first 10 rows (excluding numeric columns)
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except Exception:
            pass

    raise ValueError("Could not automatically detect time column.")

def align_data(lab_file, rt_file, output_file):
    """Aligns laboratory data with real-time data using merge_asof."""

    # Load files
    print(f"Loading lab data from {lab_file}...")
    lab_df = pd.read_excel(lab_file)
    print(f"Loading real-time data from {rt_file}...")
    rt_df = pd.read_excel(rt_file)

    # Detect time columns
    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    print(f"Detected lab time column: {lab_time_col}")
    print(f"Detected real-time time column: {rt_time_col}")

    # Convert to datetime and drop NaT
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(by=lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(by=rt_time_col)

    # Perform alignment using merge_asof (backward direction)
    print("Aligning data...")
    aligned_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Determine real-time columns to check for missing values after merge
    # Handles cases where suffixes might not be added if names differ
    rt_cols_to_check = [c for c in aligned_df.columns if c.endswith('_rt')]
    if not rt_cols_to_check:
        # If no suffixes were added, try to find original rt columns except the time col
        rt_original_cols = [c for c in rt_df.columns if c != rt_time_col]
        rt_cols_to_check = [c for c in rt_original_cols if c in aligned_df.columns]

    if rt_cols_to_check:
        aligned_df = aligned_df.dropna(subset=rt_cols_to_check, how='all')

    # Save the result
    print(f"Saving aligned data to {output_file}...")
    aligned_df.to_excel(output_file, index=False)
    print(f"Data alignment complete. Output shape: {aligned_df.shape}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data for soft sensing.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data .xlsx file")
    parser.add_argument("rt_data_file", help="Path to the real-time data .xlsx file")
    parser.add_argument("-o", "--output", default="aligned_data.xlsx", help="Path to the output .xlsx file")

    args = parser.parse_args()

    try:
        align_data(args.lab_data_file, args.rt_data_file, args.output)
    except Exception as e:
        print(f"Error during alignment: {e}")
