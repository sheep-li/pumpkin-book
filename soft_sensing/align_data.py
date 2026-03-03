import pandas as pd
import argparse
import sys
import numpy as np

def detect_timestamp_column(df):
    """
    Automatically detects the timestamp column in a dataframe by checking for
    keywords or datetime data types.
    Keywords: 'time', 'timestamp', 'date', 'datetime', '时间'
    """
    # 1. Check for datetime types
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check column names with keywords
    keywords = ['time', 'timestamp', 'date', 'datetime', '时间']
    for col in df.columns:
        col_lower = str(col).lower()
        if any(keyword in col_lower for keyword in keywords):
            return col

    # 3. Try parsing string columns as datetime to see if they fit
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]) or pd.api.types.is_object_dtype(df[col]):
            try:
                pd.to_datetime(df[col].dropna().iloc[:5], errors='raise')
                return col
            except:
                continue

    return None

def align_datasets(lab_file, rt_file, output_file=None):
    """
    Aligns low-frequency lab data with high-frequency real-time data using merge_asof backward.
    """
    print(f"Loading lab data from {lab_file}...")
    lab_df = pd.read_excel(lab_file)
    print(f"Loading real-time data from {rt_file}...")
    rt_df = pd.read_excel(rt_file)

    lab_time_col = detect_timestamp_column(lab_df)
    rt_time_col = detect_timestamp_column(rt_df)

    if not lab_time_col:
        raise ValueError("Could not auto-detect timestamp column in lab data.")
    if not rt_time_col:
        raise ValueError("Could not auto-detect timestamp column in real-time data.")

    print(f"Detected lab timestamp column: '{lab_time_col}'")
    print(f"Detected real-time timestamp column: '{rt_time_col}'")

    # Ensure datetime format and sort for merge_asof
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Rename rt time col to match lab time col for merge
    if rt_time_col != lab_time_col:
        rt_df = rt_df.rename(columns={rt_time_col: lab_time_col})

    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=lab_time_col)

    # Use merge_asof to align rt_df to lab_df.
    # direction='backward' matches rt data to the closest preceding lab data timestamp or exact.
    # Typically, we want to match lab data (low freq) with real-time data (high freq).
    # Actually, the requirement says "match real-time data to the closest preceding lab data timestamp"
    # So we want for each RT point, the closest preceding Lab point?
    # Wait, the memory says: "uses pandas.merge_asof with direction='backward' to match real-time data to the closest preceding lab data timestamp."
    # If we want to align, we typically merge lab into rt or rt into lab.
    # If lab is low frequency (e.g., 1 reading/hour) and rt is high frequency (1 reading/minute),
    # aligning them means we either want to predict the lab value using rt values up to that point.
    # Usually, we match lab data with the real-time data at that exact moment or just before it.
    # Wait, if we use `pd.merge_asof(lab_df, rt_df, on=lab_time_col, direction='backward')`,
    # for each lab sample timestamp, it finds the closest real-time timestamp <= the lab timestamp.
    # This matches the memory: "match real-time data to the closest preceding lab data timestamp" - this implies for each LAB timestamp, we get the closest preceding REAL-TIME data. Wait.
    # Let's read memory carefully: "match real-time data to the closest preceding lab data timestamp."
    # Actually, if we do `pd.merge_asof(lab_df, rt_df, on=time_col, direction='backward')`,
    # it means for each row in the left DataFrame (lab_df), we find the closest row in the right DataFrame (rt_df) where right_time <= left_time.
    # This means "find the closest preceding real-time data for each lab data timestamp".
    # Or if the memory means `pd.merge_asof(rt_df, lab_df, direction='backward')`, it would match lab data to the closest preceding rt data timestamp...
    # The standard soft sensing pipeline matches high-freq sensor data to low-freq lab data to create training samples.
    # We will use `pd.merge_asof(lab_df, rt_df, on=lab_time_col, direction='backward')`.

    aligned_df = pd.merge_asof(lab_df, rt_df, on=lab_time_col, direction='backward')

    # Drop rows where rt data might not have been found (e.g. lab data starts before rt data)
    aligned_df = aligned_df.dropna()

    if output_file:
        aligned_df.to_excel(output_file, index=False)
        print(f"Aligned data saved to {output_file}")

    return aligned_df

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align Lab and Real-Time Data")
    parser.add_argument("lab_data", help="Path to lab data excel file")
    parser.add_argument("rt_data", help="Path to real-time data excel file")
    parser.add_argument("-o", "--output", default="aligned_data.xlsx", help="Output file path")

    args = parser.parse_args()
    try:
        align_datasets(args.lab_data, args.rt_data, args.output)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
