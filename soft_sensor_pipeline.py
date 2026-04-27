import argparse
import pandas as pd
import numpy as np

def detect_time_column(df):
    """
    Detects the time column in a dataframe by checking common names ('time', 'date')
    or by attempting to parse the first 10 rows using pd.to_datetime, excluding numeric columns.
    """
    # 1. Check for common column names (case-insensitive)
    for col in df.columns:
        if str(col).lower() in ['time', 'date', 'timestamp', 'datetime']:
            return col

    # 2. Try parsing non-numeric columns
    # Exclude numeric types to avoid parsing integers as timestamps erroneously
    non_numeric_cols = df.select_dtypes(exclude=[np.number]).columns
    for col in non_numeric_cols:
        try:
            # Check the first 10 non-null values
            sample = df[col].dropna().head(10)
            if sample.empty:
                continue
            pd.to_datetime(sample)
            return col
        except (ValueError, TypeError):
            continue

    raise ValueError("Could not automatically detect a time column in the dataset.")

def align_data(lab_data_path, rt_data_path, output_path):
    print(f"Loading lab data from {lab_data_path}...")
    df_lab = pd.read_excel(lab_data_path)
    print(f"Loading real-time data from {rt_data_path}...")
    df_rt = pd.read_excel(rt_data_path)

    lab_time_col = detect_time_column(df_lab)
    rt_time_col = detect_time_column(df_rt)

    print(f"Detected lab time column: '{lab_time_col}'")
    print(f"Detected real-time time column: '{rt_time_col}'")

    # Convert time columns to datetime
    df_lab[lab_time_col] = pd.to_datetime(df_lab[lab_time_col])
    df_rt[rt_time_col] = pd.to_datetime(df_rt[rt_time_col])

    # Filter out NaNs in time columns
    df_lab = df_lab.dropna(subset=[lab_time_col])
    df_rt = df_rt.dropna(subset=[rt_time_col])

    # Sort both dataframes by time column (required for merge_asof)
    df_lab = df_lab.sort_values(by=lab_time_col)
    df_rt = df_rt.sort_values(by=rt_time_col)

    # Perform alignment using pandas.merge_asof with direction='backward'
    print("Aligning data...")
    merged_df = pd.merge_asof(
        df_lab,
        df_rt,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt') # Prevent column name collision if both have same non-time columns
    )

    # Apply dropna on merged dataframe for real-time columns
    rt_cols_to_check = [col for col in df_rt.columns if col != rt_time_col]
    # In case of suffixes
    rt_cols_in_merged = [col + '_rt' if col in df_lab.columns and col != rt_time_col else col for col in rt_cols_to_check]

    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all').reset_index(drop=True)

    print(f"Saving aligned data to {output_path}...")
    merged_df.to_excel(output_path, index=False)
    print("Done!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing tasks.")
    parser.add_argument("lab_data", help="Path to the laboratory data .xlsx file")
    parser.add_argument("rt_data", help="Path to the real-time data .xlsx file")
    parser.add_argument("-o", "--output", default="aligned_output.xlsx", help="Path to the output aligned .xlsx file (default: aligned_output.xlsx)")

    args = parser.parse_args()

    align_data(args.lab_data, args.rt_data, args.output)
