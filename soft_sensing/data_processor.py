import pandas as pd
import numpy as np

def detect_time_column(df):
    """Detect the time column in a dataframe."""
    common_names = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']

    # 1. Check for datetime dtype
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check for common column names
    for col in df.columns:
        if str(col).lower() in common_names:
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except:
                pass

    # 3. Check parsing success rate
    for col in df.columns:
        if df[col].dtype == 'object' or df[col].dtype.name == 'string':
            non_null_vals = df[col].dropna()
            if len(non_null_vals) > 0:
                parsed = pd.to_datetime(non_null_vals, errors='coerce')
                success_rate = parsed.notna().sum() / len(non_null_vals)
                if success_rate > 0.8:
                    df[col] = pd.to_datetime(df[col])
                    return col

    raise ValueError("Could not detect time column.")

def align_data(lab_file, rt_file):
    """Align laboratory and real-time data."""
    # Read files
    lab_df = pd.read_excel(lab_file)
    rt_df = pd.read_excel(rt_file)

    # Detect time columns
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    # Sort by time
    lab_df = lab_df.sort_values(by=lab_time_col).reset_index(drop=True)
    rt_df = rt_df.sort_values(by=rt_time_col).reset_index(drop=True)

    # Merge asof
    # Laboratory data is the base (left)
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    # Drop NaNs to prevent models from crashing
    merged_df = merged_df.dropna().reset_index(drop=True)

    return merged_df, lab_time_col
