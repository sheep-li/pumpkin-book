import pandas as pd
import numpy as np

def find_time_column(df):
    """
    Find the time column in a dataframe based on datetime data types or
    common headers like 'time', 'date', '时间', '日期', 'timestamp', 'datetime'.
    """
    # Check for datetime columns
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check for common headers
    common_headers = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_headers:
            return col

    # Try to convert columns to datetime to see if any works
    for col in df.columns:
        if df[col].dtype == object or df[col].dtype == str:
            # Check if majority of non-null values can be converted to datetime
            non_null = df[col].dropna()
            if not non_null.empty:
                converted = pd.to_datetime(non_null, errors='coerce')
                # If more than 80% can be converted, consider it a time column
                if converted.notna().sum() / len(non_null) > 0.8:
                    return col

    raise ValueError("Could not find a time column in the dataframe. Expected headers: {}".format(common_headers))

def align_data(lab_data_path, rt_data_path, output_path):
    """
    Reads laboratory and real-time data from excel, aligns them using the nearest
    timestamp, and saves the output to a new excel file.
    Laboratory data is used as the base (left dataframe).
    """
    print(f"Reading lab data from {lab_data_path}...")
    lab_df = pd.read_excel(lab_data_path)

    print(f"Reading real-time data from {rt_data_path}...")
    rt_df = pd.read_excel(rt_data_path)

    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    print(f"Detected lab time column: {lab_time_col}")
    print(f"Detected real-time time column: {rt_time_col}")

    # Ensure time columns are datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col], errors='coerce')
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col], errors='coerce')

    # Drop rows with invalid time
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort by time
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # merge_asof requires unique keys, drop duplicate timestamps in rt_df
    rt_df = rt_df.drop_duplicates(subset=[rt_time_col], keep='last')

    # Rename time columns to be the same, so we only have one time column in the result
    # We'll use the lab time column name
    rt_df = rt_df.rename(columns={rt_time_col: lab_time_col})

    # Align data
    print("Aligning data...")
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        on=lab_time_col,
        direction='nearest'
    )

    print(f"Saving aligned data to {output_path}...")
    merged_df.to_excel(output_path, index=False)
    print("Alignment complete.")
    return merged_df
