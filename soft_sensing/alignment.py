import pandas as pd
import numpy as np

def detect_time_column(df):
    """
    Detect time column based on datetime type or common headers.
    Common headers: 'time', 'date', '时间', '日期', 'timestamp', 'datetime'
    """
    # First, check for columns of datetime type
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Second, check for common names (case-insensitive)
    common_names = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # If not found, try to convert the first column to datetime and see if it works
    first_col = df.columns[0]
    try:
        pd.to_datetime(df[first_col])
        return first_col
    except (ValueError, TypeError):
        pass

    raise ValueError("Could not automatically detect time column.")

def align_data(lab_df, rt_df):
    """
    Align laboratory data and real-time data based on time.
    Laboratory data is sparse, real-time data is frequent.
    Uses pandas.merge_asof with direction='nearest'.
    """
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    # Ensure both are datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort dataframes by time
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Rename RT time column to match lab time column for the merge
    if lab_time_col != rt_time_col:
        rt_df = rt_df.rename(columns={rt_time_col: lab_time_col})

    # Perform alignment
    # Left dataframe is lab_df (sparse), right is rt_df (frequent)
    aligned_df = pd.merge_asof(lab_df, rt_df, on=lab_time_col, direction='nearest')

    return aligned_df, lab_time_col
