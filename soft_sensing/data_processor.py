import pandas as pd
import numpy as np

def detect_time_column(df):
    """
    Detects the time column in a dataframe based on data types, column names, or parsing capability.
    """
    # 1. Check for datetime datatype
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check for common header names
    common_names = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # 3. Attempt string parsing (>80% success)
    for col in df.columns:
        if df[col].dtype == object or df[col].dtype.name == 'category' or df[col].dtype == str:
            # check if >80% non-null are parsable
            non_null_series = df[col].dropna()
            if len(non_null_series) == 0:
                continue
            parsed = pd.to_datetime(non_null_series, errors='coerce')
            success_rate = parsed.notna().sum() / len(non_null_series)
            if success_rate > 0.8:
                return col

    return None

def process_and_align_data(lab_file, rt_file):
    """
    Loads lab and rt data, detects time columns, sorts and merges them.
    """
    try:
        lab_df = pd.read_excel(lab_file)
        rt_df = pd.read_excel(rt_file)
    except Exception as e:
        raise ValueError(f"Error reading Excel files: {e}")

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    if not lab_time_col:
        raise ValueError("Could not detect time column in laboratory data.")
    if not rt_time_col:
        raise ValueError("Could not detect time column in real-time data.")

    # Convert to datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col], errors='coerce')
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col], errors='coerce')

    # Drop rows where time is NaT
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort by time
    lab_df = lab_df.sort_values(by=lab_time_col).reset_index(drop=True)
    rt_df = rt_df.sort_values(by=rt_time_col).reset_index(drop=True)

    # To merge with pandas.merge_asof, both dataframes must be sorted by the key,
    # and we need to use the exact same column name if using 'on'.
    # Or use left_on and right_on
    merged_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='backward')

    return merged_df, lab_time_col
