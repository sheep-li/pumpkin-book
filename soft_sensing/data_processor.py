import pandas as pd
import numpy as np
import os

def find_time_column(df):
    """
    Automatically detects the time column based on common headers, datetime dtype,
    or checking if >80% of non-null values can be parsed as datetime.
    """
    # 1. Check for common time headers
    common_headers = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_headers:
            return col

    # 2. Check for datetime dtype
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 3. Check if >80% of non-null string/object values can be parsed as datetime
    for col in df.columns:
        if df[col].dtype == 'object' or df[col].dtype == 'string':
            non_null_values = df[col].dropna()
            if len(non_null_values) == 0:
                continue

            parsed = pd.to_datetime(non_null_values, errors='coerce')
            valid_ratio = parsed.notna().sum() / len(non_null_values)

            if valid_ratio > 0.8:
                return col

    raise ValueError("Could not automatically detect time column.")

def align_data(lab_data_path, rt_data_path, output_path):
    """
    Reads laboratory and real-time data from Excel files, aligns them based on
    timestamps using merge_asof with direction='backward', and saves to a new Excel file.
    """
    # Read data
    lab_df = pd.read_excel(lab_data_path)
    rt_df = pd.read_excel(rt_data_path)

    # Find time columns
    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    # Convert to datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort by time column
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Align data using merge_asof
    # Laboratory data is the base (left) dataframe
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    # Save to Excel
    merged_df.to_excel(output_path, index=False)

    return output_path
