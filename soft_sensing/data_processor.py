import pandas as pd
import numpy as np

def find_time_column(df):
    """
    Find the time column in a dataframe based on dtype, common names, or parsing first 10 rows.
    """
    # 1. Check for datetime dtype
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check for common column names
    common_names = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # 3. Try parsing first 10 rows
    for col in df.columns:
        try:
            pd.to_datetime(df[col].head(10), errors='raise')
            return col
        except (ValueError, TypeError):
            continue

    raise ValueError("Could not automatically identify a time column.")

def align_data(lab_file, rt_file, output_file=None):
    """
    Align laboratory data and real-time data using pandas.merge_asof.
    lab_file: laboratory data (sparse, target measurements) - used as left dataframe
    rt_file: real-time data (frequent) - used as right dataframe
    """
    # Load the excel files
    lab_df = pd.read_excel(lab_file)
    rt_df = pd.read_excel(rt_file)

    # Find time columns
    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    # Ensure they are datetime types
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort by time column, which is required by merge_asof
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Forward and backward fill real-time data to handle minor missing values
    rt_df = rt_df.ffill().bfill()

    # Align data using merge_asof
    # Backward direction ensures we don't leak future data
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    # Drop NAs introduced by merge and reset index
    merged_df = merged_df.dropna().reset_index(drop=True)

    if output_file:
        merged_df.to_excel(output_file, index=False)
        return output_file

    return merged_df
