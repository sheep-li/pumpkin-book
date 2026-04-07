import pandas as pd
import numpy as np

def detect_time_column(df):
    """
    Detects the time column in a pandas DataFrame.
    It checks based on datetime data types, common headers, or by verifying that >80%
    of non-null object/string values can be successfully parsed by `pd.to_datetime`.
    """
    # 1. Check for datetime dtype
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check common headers
    common_time_names = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_time_names:
            return col

    # 3. Check parsing > 80% non-null string values
    for col in df.columns:
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            non_null_series = df[col].dropna()
            if len(non_null_series) == 0:
                continue
            parsed = pd.to_datetime(non_null_series, errors='coerce')
            success_rate = parsed.notna().mean()
            if success_rate > 0.8:
                return col

    return None

def align_data(lab_df, rt_df):
    """
    Aligns laboratory and real-time data using pandas.merge_asof.
    lab_df is used as the base (left dataframe) to prevent future data leakage.
    Dataframes must be sorted by the time column prior to merging.
    """
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    if not lab_time_col:
        raise ValueError("Could not detect time column in laboratory data.")
    if not rt_time_col:
        raise ValueError("Could not detect time column in real-time data.")

    # Parse to datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col], errors='coerce')
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col], errors='coerce')

    # Drop rows with NaT in time column
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort by time
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Rename real-time time column to match lab_df if they are different,
    # to make merge_asof easier
    if lab_time_col != rt_time_col:
        rt_df = rt_df.rename(columns={rt_time_col: lab_time_col})

    # merge_asof
    merged_df = pd.merge_asof(lab_df, rt_df, on=lab_time_col, direction='backward')
    return merged_df, lab_time_col
