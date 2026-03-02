import pandas as pd
import argparse
import os

def detect_timestamp_col(df):
    """
    Detect the timestamp column in a DataFrame based on keywords or datatypes.
    """
    keywords = ['time', 'timestamp', 'date', 'datetime', '时间']

    # Check column names
    for col in df.columns:
        if any(keyword in str(col).lower() for keyword in keywords):
            return col

    # Check data types if no keyword matches
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    raise ValueError("Could not automatically detect a timestamp column.")

def align_data(lab_data_path, rt_data_path, output_path=None):
    """
    Reads lab and real-time data, automatically detects timestamp columns,
    aligns them using backward merge, and returns the aligned DataFrame.
    """
    print(f"Reading lab data from {lab_data_path}...")
    lab_data = pd.read_excel(lab_data_path)

    print(f"Reading real-time data from {rt_data_path}...")
    rt_data = pd.read_excel(rt_data_path)

    lab_ts_col = detect_timestamp_col(lab_data)
    rt_ts_col = detect_timestamp_col(rt_data)

    print(f"Detected lab timestamp column: '{lab_ts_col}'")
    print(f"Detected real-time timestamp column: '{rt_ts_col}'")

    # Convert to datetime and sort
    lab_data[lab_ts_col] = pd.to_datetime(lab_data[lab_ts_col])
    rt_data[rt_ts_col] = pd.to_datetime(rt_data[rt_ts_col])

    lab_data = lab_data.sort_values(by=lab_ts_col).dropna(subset=[lab_ts_col])
    rt_data = rt_data.sort_values(by=rt_ts_col).dropna(subset=[rt_ts_col])

    # Merge using backward direction
    # The lab data is the base (left), we find the closest preceding rt data (right)
    print("Aligning data using merge_asof (backward)...")
    aligned_data = pd.merge_asof(
        lab_data,
        rt_data,
        left_on=lab_ts_col,
        right_on=rt_ts_col,
        direction='backward',
        suffixes=('_lab', '_rt')
    )

    # Drop the redundant timestamp column from rt_data if it exists
    if rt_ts_col in aligned_data.columns and rt_ts_col != lab_ts_col:
        pass # Keep it for reference or drop it. We will keep it.

    if output_path:
        print(f"Saving aligned data to {output_path}...")
        aligned_data.to_excel(output_path, index=False)
        print("Done.")

    return aligned_data

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align lab data and real-time data based on timestamps.")
    parser.add_argument("lab_data_file", help="Path to the lab data Excel file.")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file.")
    parser.add_argument("-o", "--output", help="Path to save the aligned data.", required=True)

    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.output)
