import pandas as pd
import numpy as np

def find_time_column(df):
    """
    Auto-detect the time column in a dataframe based on dtypes, headers, and parsing.
    """
    # 1. Check for datetime dtype
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check headers
    time_headers = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in time_headers:
            return col

    # 3. Check by parsing
    for col in df.columns:
        try:
            pd.to_datetime(df[col].head(10), errors='raise')
            return col
        except (ValueError, TypeError):
            pass

    raise ValueError("Could not find a time column in the dataframe")

def align_data(lab_df, rt_df):
    """
    Align lab and real-time data using pandas.merge_asof.
    Dataframes must be sorted by the time column prior to merging.
    """
    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    # Ensure time columns are datetime and sorted
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Merge using merge_asof
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    # Drop rows with NaNs introduced by the merge and reset index
    merged_df = merged_df.dropna().reset_index(drop=True)
    return merged_df

def split_data(df):
    """
    Sequentially split time-series data into 70% train, 15% validation, and 15% test sets.
    """
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    return train_df, val_df, test_df

def select_features(train_df, target_col, threshold=0.1):
    """
    Compute absolute Pearson correlation on strictly numeric columns of the training set.
    """
    numeric_df = train_df.select_dtypes(include=[np.number])
    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column '{target_col}' must be numeric")

    correlations = numeric_df.corr()[target_col].abs()
    selected_features = correlations[correlations > threshold].index.tolist()

    # Remove target column from features if it's there
    if target_col in selected_features:
        selected_features.remove(target_col)

    return selected_features
