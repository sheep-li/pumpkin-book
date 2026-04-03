import pandas as pd
import numpy as np

def find_time_column(df):
    """
    Find the time column in a dataframe based on common names or datetime dtype.
    """
    common_names = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # Check for datetime dtype
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Try to convert columns to datetime to see if any works
    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                pd.to_datetime(df[col])
                return col
            except (ValueError, TypeError):
                continue

    raise ValueError("Could not automatically identify a time column.")

def align_data(lab_df, rt_df):
    """
    Align laboratory (left) and real-time (right) data using merge_asof.
    Laboratory data is sparse target, real-time data is more frequent.
    Returns merged dataframe.
    """
    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    # Ensure datetime type
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort by time for merge_asof
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # merge_asof matches the exact time or nearest past time
    # Lab data is left because it's the target and we want to predict it using rt data
    merged_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='nearest')

    # Forward fill then backward fill
    merged_df = merged_df.ffill().bfill()

    return merged_df, lab_time_col

def split_data(df, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    Sequentially split data into train, validation, and test sets.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-5, "Ratios must sum to 1"

    n = len(df)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    return train_df, val_df, test_df

def select_features(train_df, target_col, time_col, threshold=0.1):
    """
    Select features based on Pearson correlation on the training set.
    """
    # Select only numeric columns
    numeric_df = train_df.select_dtypes(include=[np.number])

    # Ensure target is in the numeric df
    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column '{target_col}' must be numeric.")

    correlations = numeric_df.corrwith(numeric_df[target_col])

    # Drop the target column and time column if present in numeric
    if target_col in correlations:
        correlations = correlations.drop(target_col)
    if time_col in correlations:
        correlations = correlations.drop(time_col)

    # Select features with absolute correlation > threshold
    selected_features = correlations[correlations.abs() > threshold].index.tolist()

    return selected_features
