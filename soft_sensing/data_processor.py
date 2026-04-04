import pandas as pd
import numpy as np

def detect_time_column(df):
    """
    Detects the time column in a dataframe based on datetime dtypes,
    common names, or whether >80% of string/object values can be parsed as datetimes.
    Returns the name of the time column, or raises ValueError if not found.
    """
    # Check for datetime dtype
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check common column names
    common_names = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_names:
            try:
                # Attempt to convert to ensure it's actually parseable
                df[col] = pd.to_datetime(df[col])
                return col
            except:
                pass

    # Check by parsing >80% of string/object columns
    for col in df.columns:
        if df[col].dtype == 'object' or df[col].dtype.name == 'category':
            non_null_series = df[col].dropna()
            if len(non_null_series) == 0:
                continue

            parsed = pd.to_datetime(non_null_series, errors='coerce')
            success_rate = parsed.notna().sum() / len(non_null_series)

            if success_rate > 0.8:
                df[col] = pd.to_datetime(df[col], errors='coerce')
                return col

    raise ValueError("Could not automatically detect time column.")

def align_data(lab_df, rt_df):
    """
    Aligns laboratory and real-time data using merge_asof.
    lab_df is the base (left), rt_df is the real-time data (right).
    """
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    # Sort both dataframes by their respective time columns
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # If time columns have different names, rename the right one to match the left one for merging
    if lab_time_col != rt_time_col:
        rt_df = rt_df.rename(columns={rt_time_col: lab_time_col})

    # Drop rows where time column is NaT
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[lab_time_col])

    # Merge using merge_asof
    # Use 'backward' direction to prevent future data leakage in time-series forecasting context
    merged_df = pd.merge_asof(lab_df, rt_df, on=lab_time_col, direction='backward')

    # Use ffill and bfill directly on the merged dataframe
    merged_df = merged_df.ffill().bfill()

    return merged_df, lab_time_col


def split_data(df):
    """
    Sequentially splits data into 70% training, 15% validation, and 15% testing.
    """
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    return train_df, val_df, test_df

def select_features(train_df, target_col, exclude_cols=None):
    """
    Computes Pearson correlation on strictly numeric columns in train_df.
    Selects features with an absolute correlation > 0.1 to the target variable.
    Returns a list of selected feature columns.
    """
    if exclude_cols is None:
        exclude_cols = []

    # Get numeric columns
    numeric_df = train_df.select_dtypes(include=[np.number])

    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column '{target_col}' must be numeric.")

    # Calculate correlations
    corr_matrix = numeric_df.corr()
    target_corr = corr_matrix[target_col].drop(target_col, errors='ignore')

    # Filter features based on correlation > 0.1
    selected_features = target_corr[target_corr.abs() > 0.1].index.tolist()

    # Exclude unwanted columns (like time column if it got parsed as numeric)
    selected_features = [f for f in selected_features if f not in exclude_cols]

    return selected_features
