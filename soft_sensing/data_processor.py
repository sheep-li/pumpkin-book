import pandas as pd
import numpy as np

def detect_time_column(df):
    time_keywords = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']

    # Check by datatype
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check by keywords
    for col in df.columns:
        if str(col).lower() in time_keywords:
            return col

    # Try parsing the first 10 rows
    for col in df.columns:
        try:
            pd.to_datetime(df[col].head(10), errors='raise')
            return col
        except Exception:
            continue

    raise ValueError("Could not detect time column")

def align_data(lab_df, rt_df):
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    merged_df = merged_df.dropna().reset_index(drop=True)
    return merged_df, lab_time_col
