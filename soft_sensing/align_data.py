import argparse
import pandas as pd
import numpy as np

def find_timestamp_column(df):
    """
    Finds the timestamp column in a dataframe by checking keywords or datetime data types.
    Keywords: 'time', 'timestamp', 'date', 'datetime', '时间'
    """
    keywords = ['time', 'timestamp', 'date', 'datetime', '时间']
    for col in df.columns:
        if any(kw in str(col).lower() for kw in keywords):
            return col

    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    return None

def align_data(lab_data_path, rt_data_path, output_path=None):
    """
    Aligns high-frequency real-time data with low-frequency lab data.
    """
    print(f"Loading lab data from {lab_data_path}...")
    lab_df = pd.read_excel(lab_data_path)

    print(f"Loading real-time data from {rt_data_path}...")
    rt_df = pd.read_excel(rt_data_path)

    lab_ts_col = find_timestamp_column(lab_df)
    rt_ts_col = find_timestamp_column(rt_df)

    if lab_ts_col is None:
        raise ValueError("Could not find a timestamp column in the lab data.")
    if rt_ts_col is None:
        raise ValueError("Could not find a timestamp column in the real-time data.")

    print(f"Found timestamp column in lab data: {lab_ts_col}")
    print(f"Found timestamp column in real-time data: {rt_ts_col}")

    # Ensure they are datetime
    lab_df[lab_ts_col] = pd.to_datetime(lab_df[lab_ts_col])
    rt_df[rt_ts_col] = pd.to_datetime(rt_df[rt_ts_col])

    # Rename to a common name for merging, or just sort and use merge_asof
    lab_df = lab_df.sort_values(by=lab_ts_col)
    rt_df = rt_df.sort_values(by=rt_ts_col)

    print("Aligning data using backward direction...")
    # pandas.merge_asof requires left and right dataframes to be sorted by the key
    # It matches each row in left (lab_df) with the closest row in right (rt_df) looking backward
    aligned_df = pd.merge_asof(
        lab_df, rt_df,
        left_on=lab_ts_col,
        right_on=rt_ts_col,
        direction='backward',
        suffixes=('_lab', '_rt')
    )

    if output_path:
        print(f"Saving aligned data to {output_path}...")
        aligned_df.to_excel(output_path, index=False)
        print("Done!")

    return aligned_df

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align lab data with real-time data.")
    parser.add_argument("lab_data_file", help="Path to the lab data Excel file")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file")
    parser.add_argument("-o", "--output", dest="output_file", help="Path to save the output Excel file", required=True)

    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.output_file)
