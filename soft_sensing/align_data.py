import argparse
import pandas as pd
import numpy as np

def find_timestamp_column(df):
    """
    Find the timestamp column in a dataframe based on keywords or datatypes.
    """
    keywords = ['time', 'timestamp', 'date', 'datetime', '时间']

    # Check column names for keywords (case-insensitive)
    for col in df.columns:
        if any(keyword in str(col).lower() for keyword in keywords):
            return col

    # Check data types for datetime
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    return None

def align_data(lab_file, rt_file, output_file=None):
    """
    Align low-frequency lab data with high-frequency real-time data.
    """
    # Load data
    try:
        lab_df = pd.read_excel(lab_file)
        rt_df = pd.read_excel(rt_file)
    except Exception as e:
        print(f"Error reading Excel files: {e}")
        raise

    # Find timestamp columns
    lab_time_col = find_timestamp_column(lab_df)
    rt_time_col = find_timestamp_column(rt_df)

    if not lab_time_col:
        raise ValueError(f"Could not automatically detect timestamp column in lab data file {lab_file}.")
    if not rt_time_col:
        raise ValueError(f"Could not automatically detect timestamp column in real-time data file {rt_file}.")

    # Convert to datetime if they are not already
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort by timestamp (required for merge_asof)
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Use merge_asof to align
    # We want to match real-time data to the closest preceding lab data timestamp
    # Wait, the prompt says "match real-time data to the closest preceding lab data timestamp"
    # Or usually, we want to align lab data (which is low frequency) with real-time data?
    # Actually, memory says:
    # "The data alignment implementation (`align_data.py`) uses `pandas.merge_asof` with `direction='backward'` to match real-time data to the closest preceding lab data timestamp."
    # Wait, if we use merge_asof on lab_df and rt_df, the left dataframe should be the one we are evaluating at.
    # Usually, we have lab data (y) at specific times, and we want to find the closest preceding real-time data (X) for that lab data timestamp.
    # Let's align lab_df with rt_df.
    # "match real-time data to the closest preceding lab data timestamp"
    # Actually, if we use `pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='backward')`
    # It means for each row in lab_df, find the last row in rt_df where rt_time_col <= lab_time_col.

    aligned_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    # If the column names differ, keep the lab_time_col and drop rt_time_col if it's there
    if lab_time_col != rt_time_col and rt_time_col in aligned_df.columns:
        aligned_df.drop(columns=[rt_time_col], inplace=True)

    if output_file:
        aligned_df.to_excel(output_file, index=False)
        print(f"Data successfully aligned and saved to {output_file}")

    return aligned_df

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Align lab data with real-time data.")
    parser.add_argument("lab_data_file", help="Path to the low-frequency lab data Excel file.")
    parser.add_argument("rt_data_file", help="Path to the high-frequency real-time data Excel file.")
    parser.add_argument("-o", "--output_file", required=True, help="Path to the output aligned Excel file.")

    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.output_file)
