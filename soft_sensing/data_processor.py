import pandas as pd
import numpy as np
import warnings

def detect_time_column(df):
    """
    Auto-detect the time column in a dataframe.
    """
    # 1. By datatype
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. By header name
    common_names = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # 3. By parsing values
    for col in df.columns:
        if df[col].dtype == object or str(df[col].dtype).startswith('str'):
            try:
                # Try parsing the first 10 non-null rows
                sample = df[col].dropna().head(10)
                if len(sample) > 0:
                    pd.to_datetime(sample, errors='raise')
                    return col
            except Exception:
                continue

    return None

def align_data(lab_path, rt_path, output_path):
    """
    Align laboratory data and real-time data based on time.
    Lab data is the base (left dataframe).
    Real-time data is matched to it (right dataframe).
    """
    lab_df = pd.read_excel(lab_path)
    rt_df = pd.read_excel(rt_path)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    if lab_time_col is None:
        raise ValueError("Could not detect time column in laboratory data.")
    if rt_time_col is None:
        raise ValueError("Could not detect time column in real-time data.")

    # Convert to datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort by time
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Merge asof
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    # Drop NaNs and reset index
    merged_df = merged_df.dropna().reset_index(drop=True)

    # Save to output path
    merged_df.to_excel(output_path, index=False)

    return output_path
