import pandas as pd
import numpy as np

def detect_time_col(df):
    """
    Detects the time column in a dataframe based on datetime data types,
    common headers, or successful parsing.
    """
    # Check if any column is already datetime type
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check common headers
    common_time_cols = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_time_cols:
            try:
                # Validate it can be converted
                pd.to_datetime(df[col].iloc[:10], errors='raise')
                return col
            except Exception:
                pass

    # Fallback: Check if string/object columns can be parsed to datetime
    for col in df.columns:
        if df[col].dtype == 'object' or df[col].dtype.name == 'string':
            # Check a sample
            sample = df[col].dropna()
            if len(sample) > 0:
                parsed = pd.to_datetime(sample.iloc[:100], errors='coerce')
                # If more than 80% of non-null values can be parsed
                if parsed.notna().sum() / len(sample.iloc[:100]) > 0.8:
                    return col

    raise ValueError("Could not automatically detect time column.")

def align_data(lab_df, rt_df):
    """
    Aligns laboratory and real-time data using pandas.merge_asof.
    Lab data is the base (left) dataframe since it contains sparse target measurements.
    """
    lab_time_col = detect_time_col(lab_df)
    rt_time_col = detect_time_col(rt_df)

    # Ensure time columns are datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort by time columns prior to merging
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Merge using merge_asof with backward direction
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    # Remove NaNs introduced by merge and reset index
    merged_df = merged_df.dropna().reset_index(drop=True)
    return merged_df

def split_data(df, train_ratio=0.7, val_ratio=0.15):
    """
    Sequentially splits time-series data into training, validation, and testing sets.
    Returns (train_df, val_df, test_df)
    """
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    return train_df, val_df, test_df
