import pandas as pd
import numpy as np

def detect_time_column(df):
    """Detect the time column in a DataFrame."""
    # First check datetime datatypes
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check by common names
    common_names = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_names:
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except Exception:
                pass
    return None

def load_and_align_data(lab_path, rt_path):
    """
    Load laboratory and real-time data, align them based on nearest timestamp.
    Lab data is the base (left) because it contains sparse target measurements.
    """
    lab_df = pd.read_excel(lab_path)
    rt_df = pd.read_excel(rt_path)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    if not lab_time_col:
        raise ValueError("Could not detect time column in laboratory data.")
    if not rt_time_col:
        raise ValueError("Could not detect time column in real-time data.")

    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Rename RT time column to match lab for merge_asof if they differ
    if rt_time_col != lab_time_col:
        rt_df = rt_df.rename(columns={rt_time_col: lab_time_col})

    merged_df = pd.merge_asof(lab_df, rt_df, on=lab_time_col, direction='nearest')

    # Handle missing values using modern pandas methods
    merged_df = merged_df.ffill().bfill()

    return merged_df, lab_time_col

def split_data(df, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """Sequentially split data into train, val, test sets."""
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    return train_df, val_df, test_df
