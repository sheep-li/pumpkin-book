import pandas as pd
import numpy as np

def detect_time_column(df):
    """
    Detects the time column in a pandas DataFrame.
    Checks for datetime types, common headers, or string parsing.
    """
    # 1. Check for datetime dtypes
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check for common headers
    common_headers = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower().strip() in common_headers:
            return col

    # 3. Check by parsing strings
    for col in df.columns:
        if df[col].dtype == 'object' or df[col].dtype == 'string':
            # Check if >80% non-null values can be parsed as datetime
            non_null_vals = df[col].dropna()
            if len(non_null_vals) > 0:
                parsed_vals = pd.to_datetime(non_null_vals, errors='coerce')
                if parsed_vals.notna().sum() / len(non_null_vals) > 0.8:
                    return col

    return None

def align_data(lab_df, rt_df):
    """
    Aligns laboratory data with real-time data using merge_asof backward.
    Laboratory data is the base.
    """
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    if lab_time_col is None:
        raise ValueError("Could not detect time column in laboratory data.")
    if rt_time_col is None:
        raise ValueError("Could not detect time column in real-time data.")

    # Standardize time columns to datetime
    if not pd.api.types.is_datetime64_any_dtype(lab_df[lab_time_col]):
        lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    if not pd.api.types.is_datetime64_any_dtype(rt_df[rt_time_col]):
        rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort by time column
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Rename RT time column to match LAB time column if they are different
    # This makes merge_asof easier
    if lab_time_col != rt_time_col:
        rt_df = rt_df.rename(columns={rt_time_col: lab_time_col})

    # Merge asof backward
    aligned_df = pd.merge_asof(lab_df, rt_df, on=lab_time_col, direction='backward')

    return aligned_df
