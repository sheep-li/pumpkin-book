import pandas as pd
import numpy as np

def find_time_column(df):
    """
    Auto-detect the time column based on datetime type or common headers.
    Common headers: 'time', 'date', '时间', '日期', 'timestamp', 'datetime'
    """
    # 1. Check for datetime dtypes
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check for common headers (case-insensitive)
    common_headers = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_headers:
            return col

    # 3. If not found, try to convert each column to datetime and see if it works
    for col in df.columns:
        try:
            # Check if at least 80% of the column can be parsed as datetime
            sample = df[col].dropna()
            if len(sample) == 0:
                continue

            # Using errors='coerce' to identify parseable dates
            parsed = pd.to_datetime(sample, errors='coerce')
            if parsed.notna().mean() >= 0.8:  # 80% threshold
                return col
        except Exception:
            pass

    return None

def align_data(lab_df, rt_df):
    """
    Align laboratory data (lab_df) and real-time data (rt_df) using inexact timestamps.
    lab_df is used as the base (left dataframe in pandas.merge_asof).
    """
    # Find time columns
    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    if not lab_time_col:
        raise ValueError("Could not auto-detect time column in laboratory data.")
    if not rt_time_col:
        raise ValueError("Could not auto-detect time column in real-time data.")

    # Convert to datetime and sort
    lab_df = lab_df.copy()
    rt_df = rt_df.copy()

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Drop NaNs in time columns to avoid errors during merge_asof
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Rename real-time time column to match lab time column for merging if they are different
    # merge_asof requires the 'on' column to have the same name in both dataframes
    if lab_time_col != rt_time_col:
        rt_df = rt_df.rename(columns={rt_time_col: lab_time_col})

    # Merge using merge_asof
    # laboratory data is left (base) because it's sparse, real-time is right (frequent)
    aligned_df = pd.merge_asof(
        lab_df,
        rt_df,
        on=lab_time_col,
        direction='nearest'
    )

    return aligned_df
