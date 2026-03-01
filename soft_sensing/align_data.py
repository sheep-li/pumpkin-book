import pandas as pd
import argparse
import os

def find_timestamp_column(df):
    """
    Automatically detects timestamp columns by checking for keywords
    ('time', 'timestamp', 'date', 'datetime', '时间') or datetime data types.
    """
    # Check for datetime dtypes
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check for keywords in column names (case-insensitive)
    keywords = ['time', 'timestamp', 'date', 'datetime', '时间']
    for col in df.columns:
        if any(keyword in str(col).lower() for keyword in keywords):
            return col

    raise ValueError("Could not find a timestamp column in the dataframe.")

def align_data(lab_data_path, rt_data_path, output_path=None):
    """
    Aligns low-frequency lab data with high-frequency real-time data using pandas.merge_asof.
    Matches real-time data to the closest preceding lab data timestamp (direction='backward').
    """
    print(f"Loading lab data from {lab_data_path}...")
    df_lab = pd.read_excel(lab_data_path)

    print(f"Loading real-time data from {rt_data_path}...")
    df_rt = pd.read_excel(rt_data_path)

    # Find timestamp columns
    lab_ts_col = find_timestamp_column(df_lab)
    rt_ts_col = find_timestamp_column(df_rt)

    print(f"Detected lab timestamp column: '{lab_ts_col}'")
    print(f"Detected RT timestamp column: '{rt_ts_col}'")

    # Ensure they are datetime objects
    df_lab[lab_ts_col] = pd.to_datetime(df_lab[lab_ts_col])
    df_rt[rt_ts_col] = pd.to_datetime(df_rt[rt_ts_col])

    # Sort both dataframes by their timestamps (required for merge_asof)
    df_lab = df_lab.sort_values(by=lab_ts_col)
    df_rt = df_rt.sort_values(by=rt_ts_col)

    # Align data: for each lab measurement, find the closest preceding real-time data point
    print("Aligning data using backward merge_asof...")

    # Rename RT timestamp col to match Lab timestamp col for the merge if they are different
    if lab_ts_col != rt_ts_col:
        df_rt = df_rt.rename(columns={rt_ts_col: lab_ts_col})
        rt_ts_col = lab_ts_col

    df_aligned = pd.merge_asof(
        df_lab,
        df_rt,
        on=lab_ts_col,
        direction='backward'
    )

    # Drop rows where real-time data wasn't found (NaNs introduced by merge_asof)
    initial_len = len(df_aligned)
    df_aligned = df_aligned.dropna(subset=df_rt.columns.drop(rt_ts_col))
    final_len = len(df_aligned)

    if initial_len != final_len:
        print(f"Dropped {initial_len - final_len} rows with missing real-time data.")

    print(f"Successfully aligned data. Output shape: {df_aligned.shape}")

    if output_path:
        print(f"Saving aligned data to {output_path}...")
        df_aligned.to_excel(output_path, index=False)
        print("Save complete.")

    return df_aligned

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align Lab and Real-Time data.")
    parser.add_argument("lab_data_file", help="Path to the low-frequency lab data (.xlsx)")
    parser.add_argument("rt_data_file", help="Path to the high-frequency real-time data (.xlsx)")
    parser.add_argument("-o", "--output_file", help="Path to output the aligned data (.xlsx)", required=True)

    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.output_file)
