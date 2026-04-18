import pandas as pd
import numpy as np

def find_time_column(df):
    """
    Automatically detect the time column in a DataFrame.
    Checks for datetime types, common headers, or by parsing the first 10 rows.
    """
    # 1. Check for datetime dtypes
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check for common time column names
    time_keywords = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in time_keywords:
            return col

    # 3. Parse first 10 rows, explicitly excluding numeric columns to prevent parsing ints as epochs
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            # Attempt to parse first 10 rows
            pd.to_datetime(df[col].head(10), errors='raise')
            return col
        except:
            continue

    return None

def align_data(lab_df, rt_df):
    """
    Align laboratory data (sparse target) and real-time data (frequent features) using pandas.merge_asof.
    """
    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    if lab_time_col is None or rt_time_col is None:
        raise ValueError("Could not automatically determine the time column in one or both files.")

    # Convert to datetime and sort (merge_asof requires sorted data)
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Merge, keeping lab data as base (left) to match inexact timestamps backwards
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    # Drop NaNs introduced by the merge and reset index
    merged_df = merged_df.dropna().reset_index(drop=True)
    return merged_df

def process_and_align_files(lab_file_path, rt_file_path, output_path):
    """
    Reads excel files, aligns them, and saves the result.
    """
    lab_df = pd.read_excel(lab_file_path)
    rt_df = pd.read_excel(rt_file_path)

    aligned_df = align_data(lab_df, rt_df)
    aligned_df.to_excel(output_path, index=False)

    return aligned_df
