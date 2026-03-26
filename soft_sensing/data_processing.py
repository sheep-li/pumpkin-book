import pandas as pd
import numpy as np

def detect_time_column(df):
    """Detect the time column in a dataframe."""
    common_names = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']

    # Check by dtype first
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check by common names (case insensitive)
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    raise ValueError("Could not detect time column. Please ensure one column is named 'time', 'date', '时间', etc.")

def align_data(lab_df, rt_df):
    """Align laboratory and real-time data using pandas.merge_asof."""
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    # Ensure time columns are datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort by time
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Merge using merge_asof
    aligned_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='nearest')

    # Fill missing values
    aligned_df = aligned_df.ffill().bfill()

    return aligned_df

def split_data(df):
    """Split data sequentially into 70% train, 15% validation, 15% test."""
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    return train_df, val_df, test_df

def select_features(train_df, target_col):
    """Select features using Pearson correlation on training set.
    Select numeric columns with abs(corr) > 0.1.
    """
    # Filter numeric columns
    numeric_df = train_df.select_dtypes(include=[np.number])

    if target_col not in numeric_df.columns:
        # Check if target_col can be converted to numeric
        try:
            train_df[target_col] = pd.to_numeric(train_df[target_col])
            numeric_df[target_col] = train_df[target_col]
        except Exception:
            raise ValueError(f"Target column '{target_col}' must be numeric for feature selection.")

    # Calculate correlations
    correlations = numeric_df.corr()[target_col].drop(target_col)

    # Select features
    selected_features = correlations[correlations.abs() > 0.1].index.tolist()

    return selected_features
