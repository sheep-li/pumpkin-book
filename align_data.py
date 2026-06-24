import pandas as pd
import numpy as np
import argparse
import sys

def detect_time_column(df):
    """Detect the time column in a DataFrame."""
    # First check if there is a column that is already datetime
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check common headers
    common_time_headers = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if any(header in str(col).lower() for header in common_time_headers):
            return col

    # Try to parse the first 10 rows
    for col in df.columns:
        # Exclude purely numeric columns
        if pd.api.types.is_numeric_dtype(df[col]):
            continue

        try:
            pd.to_datetime(df[col].head(10))
            return col
        except:
            pass

    return None

def align_data(lab_file, rt_file, output_file):
    print(f"Loading laboratory data from {lab_file}...")
    try:
        lab_df = pd.read_excel(lab_file)
    except Exception as e:
        print(f"Error loading {lab_file}: {e}")
        sys.exit(1)

    print(f"Loading real-time data from {rt_file}...")
    try:
        rt_df = pd.read_excel(rt_file)
    except Exception as e:
        print(f"Error loading {rt_file}: {e}")
        sys.exit(1)

    # Detect time columns
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    if lab_time_col is None:
        print(f"Could not automatically detect time column in {lab_file}. Please ensure it contains 'time', 'date', 'timestamp', '时间', or '日期' in the column name, or is explicitly formatted as datetime.")
        sys.exit(1)

    if rt_time_col is None:
        print(f"Could not automatically detect time column in {rt_file}. Please ensure it contains 'time', 'date', 'timestamp', '时间', or '日期' in the column name, or is explicitly formatted as datetime.")
        sys.exit(1)

    print(f"Detected laboratory time column: '{lab_time_col}'")
    print(f"Detected real-time time column: '{rt_time_col}'")

    # Convert to datetime and drop NaT
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col], errors='coerce')
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col], errors='coerce')

    initial_lab_rows = len(lab_df)
    lab_df = lab_df.dropna(subset=[lab_time_col])
    if len(lab_df) < initial_lab_rows:
        print(f"Dropped {initial_lab_rows - len(lab_df)} rows from lab data due to missing timestamps.")

    initial_rt_rows = len(rt_df)
    rt_df = rt_df.dropna(subset=[rt_time_col])
    if len(rt_df) < initial_rt_rows:
        print(f"Dropped {initial_rt_rows - len(rt_df)} rows from real-time data due to missing timestamps.")

    # Sort by time
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    print("Aligning data...")
    # Use merge_asof with direction='backward'
    # Laboratory data is the base (left) dataframe
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Handle potentially missing matched rows
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]
    # Suffix logic
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]

    # Keep only those rows where at least one real-time column matched
    initial_merged_rows = len(merged_df)
    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')
    if len(merged_df) < initial_merged_rows:
        print(f"Dropped {initial_merged_rows - len(merged_df)} rows where no real-time data was found before the laboratory timestamp.")

    # Drop the redundant right time column if it's different from the left one
    # Note: merge_asof will keep both if they have different names
    if rt_time_col != lab_time_col and rt_time_col in merged_df.columns:
        merged_df = merged_df.drop(columns=[rt_time_col])

    print(f"Alignment complete. Final shape: {merged_df.shape}")
    print(f"Saving to {output_file}...")

    try:
        merged_df.to_excel(output_file, index=False)
        print("Done!")
    except Exception as e:
        print(f"Error saving to {output_file}: {e}")
        sys.exit(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing tasks.")
    parser.add_argument("lab_file", help="Path to the laboratory data Excel file (.xlsx)")
    parser.add_argument("rt_file", help="Path to the real-time data Excel file (.xlsx)")
    parser.add_argument("-o", "--output", dest="output_file", default="aligned_data.xlsx", help="Path to save the aligned Excel file")

    args = parser.parse_args()

    align_data(args.lab_file, args.rt_file, args.output_file)
