import pandas as pd
import numpy as np
import warnings

def detect_time_column(df):
    """
    Detects the time column in a dataframe based on datetime data types,
    common names, or parsing success.
    """
    # 1. Check if any column is already datetime
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check common names
    common_names = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # 3. Check parsing success (>80%)
    for col in df.columns:
        if df[col].dtype == object or df[col].dtype == str:
            non_null_values = df[col].dropna()
            if len(non_null_values) > 0:
                parsed = pd.to_datetime(non_null_values, errors='coerce')
                if parsed.notna().sum() / len(non_null_values) > 0.8:
                    return col
    return None

def align_data(lab_file, rt_file):
    """
    Reads lab and real-time data, automatically detects time columns,
    sorts by time, and merges using backward asof.
    """
    try:
        lab_df = pd.read_excel(lab_file)
        rt_df = pd.read_excel(rt_file)
    except Exception as e:
        raise ValueError(f"Error reading excel files: {e}")

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    if not lab_time_col:
        raise ValueError("Could not detect time column in lab data.")
    if not rt_time_col:
        raise ValueError("Could not detect time column in real-time data.")

    # Convert to datetime and sort
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col], errors='coerce')
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col], errors='coerce')

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(by=lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(by=rt_time_col)

    # Perform asof merge
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    # Drop rows with NaNs and reset index
    merged_df = merged_df.dropna().reset_index(drop=True)
    return merged_df, lab_time_col

def split_data(df, train_ratio=0.7, val_ratio=0.15):
    """
    Sequentially splits data into train, val, and test sets.
    """
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    return train_df, val_df, test_df

def select_features(train_df, target_col, time_col=None, threshold=0.1):
    """
    Selects numerical features based on absolute Pearson correlation
    with the target variable (> threshold) from the training set.
    """
    numeric_df = train_df.select_dtypes(include=[np.number])
    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column '{target_col}' is not numeric or not found.")

    correlations = numeric_df.corr()[target_col].abs()

    # Select features above the threshold
    selected_features = correlations[correlations > threshold].index.tolist()

    # Ensure target column is included and time column is excluded
    if target_col in selected_features:
        selected_features.remove(target_col)
    if time_col and time_col in selected_features:
        selected_features.remove(time_col)

    return selected_features
