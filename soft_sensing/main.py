import argparse
import pandas as pd
import numpy as np

def detect_time_column(df):
    """
    Detect the time column based on common names or datetime data types.
    """
    # Check for common names (case-insensitive)
    common_names = ['time', 'date', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # Check for datetime types
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Attempt to parse the first few rows of string columns to find a datetime
    for col in df.columns:
        if df[col].dtype == object or df[col].dtype == str:
            try:
                pd.to_datetime(df[col].dropna().iloc[0])
                return col
            except (ValueError, TypeError, IndexError):
                continue

    raise ValueError("Could not automatically detect time column in the dataframe.")

def align_data(lab_data_file, rt_data_file, target_col, output_file):
    print(f"Reading lab data from {lab_data_file}...")
    lab_df = pd.read_excel(lab_data_file)

    print(f"Reading real-time data from {rt_data_file}...")
    rt_df = pd.read_excel(rt_data_file)

    lab_time_col = detect_time_column(lab_df)
    print(f"Detected time column for lab data: '{lab_time_col}'")

    rt_time_col = detect_time_column(rt_df)
    print(f"Detected time column for real-time data: '{rt_time_col}'")

    # Ensure time columns are datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort both dataframes by time column (required for merge_asof)
    lab_df = lab_df.sort_values(by=lab_time_col).reset_index(drop=True)
    rt_df = rt_df.sort_values(by=rt_time_col).reset_index(drop=True)

    print("Aligning data using nearest timestamps...")
    # merge_asof matches the left DataFrame with the right DataFrame using direction='nearest'
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='nearest',
        suffixes=('_lab', '_rt')
    )

    if target_col and target_col in merged_df.columns:
        print(f"Target column '{target_col}' is present in the merged data.")

    print(f"Saving merged data to {output_file}...")
    merged_df.to_excel(output_file, index=False)
    print("Alignment complete.")

def main():
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data for soft sensing.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data Excel file (.xlsx)")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file (.xlsx)")
    parser.add_argument("target_col", nargs="?", default=None, help="Optional target column name")
    parser.add_argument("-o", dest="output_file", required=True, help="Path to the output Excel file (.xlsx)")

    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.target_col, args.output_file)

if __name__ == "__main__":
    main()
