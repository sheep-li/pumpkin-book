import pandas as pd
import numpy as np

def find_time_column(df):
    common_headers = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']

    # Check by header first
    for col in df.columns:
        if str(col).lower() in common_headers:
            return col

    # Check by dtype
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check by parsing strings
    for col in df.columns:
        if df[col].dtype == 'object' or df[col].dtype == 'string':
            non_null_values = df[col].dropna()
            if len(non_null_values) > 0:
                parsed = pd.to_datetime(non_null_values, errors='coerce')
                valid_ratio = parsed.notna().mean()
                if valid_ratio > 0.8:
                    return col

    raise ValueError("Could not automatically detect a time column in the dataset.")

def align_data(lab_data_path, rt_data_path, output_path=None):
    # Read data
    lab_df = pd.read_excel(lab_data_path)
    rt_df = pd.read_excel(rt_data_path)

    # Find time columns
    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    # Convert to datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col], errors='coerce')
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col], errors='coerce')

    # Drop rows with invalid times
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort by time column
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Merge using merge_asof with direction='backward'
    if lab_time_col == rt_time_col:
        merged_df = pd.merge_asof(lab_df, rt_df, on=lab_time_col, direction='backward')
    else:
        merged_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='backward')

        # If the merged result has duplicate time columns, we can drop the real-time one to clean it up
        if rt_time_col in merged_df.columns and lab_time_col in merged_df.columns and rt_time_col != lab_time_col:
            merged_df = merged_df.drop(columns=[rt_time_col])

    # Save to output path if provided
    if output_path:
        merged_df.to_excel(output_path, index=False)

    return merged_df
