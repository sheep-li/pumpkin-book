import pandas as pd
import numpy as np

def find_time_column(df):
    """
    Find the time column in the dataframe.
    Checks for datetime types, common headers, or parseable string/object columns.
    """
    # 1. Check for datetime types
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check common headers
    common_headers = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_headers:
            return col

    # 3. Check if >80% of string/object values are parseable
    for col in df.columns:
        if df[col].dtype == 'object' or df[col].dtype == 'string':
            non_null_vals = df[col].dropna()
            if len(non_null_vals) > 0:
                parsed = pd.to_datetime(non_null_vals, errors='coerce')
                valid_ratio = parsed.notnull().sum() / len(non_null_vals)
                if valid_ratio > 0.8:
                    return col

    raise ValueError("Could not automatically detect a time column.")

def align_data(lab_data_path, rt_data_path, output_path=None):
    """
    Aligns sparse laboratory data with frequent real-time data.
    """
    # Read files
    lab_df = pd.read_excel(lab_data_path)
    rt_df = pd.read_excel(rt_data_path)

    # Find time columns
    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    # Convert time columns to datetime if they aren't already
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col], errors='coerce')
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col], errors='coerce')

    # Drop rows where time is null and sort
    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(by=lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(by=rt_time_col)

    # Merge asof
    # Laboratory data is base (left), right is real-time data
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    # Drop NaNs and reset index
    merged_df = merged_df.dropna().reset_index(drop=True)

    # Save to output path if provided
    if output_path:
        merged_df.to_excel(output_path, index=False)

    return merged_df
