import pandas as pd
import numpy as np

def detect_time_column(df):
    """
    Detects the time column in a dataframe by checking headers, datetime types,
    and probing the first 10 rows while excluding numeric types.
    """
    # Check for datetime dtype
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check for common headers
    common_headers = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_headers:
            return col

    # Probe first 10 rows, exclude numeric
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10), errors='raise')
            return col
        except Exception:
            continue

    raise ValueError("Could not automatically detect the time column in the dataframe.")

def load_and_align_data(lab_file, rt_file):
    """
    Loads laboratory and real-time data, detects time columns, sorts, and aligns using merge_asof.
    """
    lab_df = pd.read_excel(lab_file)
    rt_df = pd.read_excel(rt_file)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    # Ensure time columns are datetime objects
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort by time
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Align data using merge_asof
    aligned_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    # Drop NaNs and reset index
    aligned_df = aligned_df.dropna().reset_index(drop=True)

    return aligned_df

def split_data(df, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    Sequentially splits data into train, validation, and test sets.
    """
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    return train_df, val_df, test_df

def select_features(train_df, target_col, threshold=0.1):
    """
    Selects features based on Pearson correlation on the training set.
    Only numeric columns are considered.
    """
    numeric_df = train_df.select_dtypes(include=[np.number])
    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column '{target_col}' must be numeric.")

    correlations = numeric_df.corr()[target_col]

    selected_features = []
    for feature, corr in correlations.items():
        if feature != target_col and abs(corr) > threshold:
            selected_features.append(feature)

    return selected_features
