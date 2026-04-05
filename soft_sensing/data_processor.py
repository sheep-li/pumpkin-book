import pandas as pd
import numpy as np

def find_time_column(df):
    """
    Identifies the time column in a DataFrame based on dtype, common names, or parsing.
    Returns the name of the column, or raises ValueError if none is found.
    """
    # 1. Check for explicit datetime datatypes
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check for common time column names
    common_names = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower().strip() in common_names:
            return col

    # 3. Try parsing string/object columns
    for col in df.columns:
        if df[col].dtype == 'object' or pd.api.types.is_string_dtype(df[col]):
            non_nulls = df[col].dropna()
            if len(non_nulls) == 0:
                continue

            # Sample up to 100 values to check
            sample = non_nulls.head(100)
            parsed = pd.to_datetime(sample, errors='coerce')
            valid_ratio = parsed.notnull().mean()

            if valid_ratio > 0.8:
                return col

    raise ValueError("Could not automatically identify a time column.")

def align_data(lab_df, rt_df):
    """
    Aligns real-time data to lab data based on their time columns using backward merge_asof.
    Lab data is the base (left) dataframe, meaning real-time data is matched to lab data timestamps.
    """
    # Identify time columns
    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    # Convert to datetime and drop invalid rows
    lab_df = lab_df.copy()
    rt_df = rt_df.copy()

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col], errors='coerce')
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col], errors='coerce')

    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort by time
    lab_df = lab_df.sort_values(by=lab_time_col).reset_index(drop=True)
    rt_df = rt_df.sort_values(by=rt_time_col).reset_index(drop=True)

    # Perform backward asof merge
    # Rename RT time column to match lab time column temporarily for merge if they differ
    merged_df = pd.merge_asof(
        lab_df,
        rt_df.rename(columns={rt_time_col: lab_time_col}),
        on=lab_time_col,
        direction='backward'
    )

    return merged_df
