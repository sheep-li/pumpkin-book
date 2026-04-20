import pandas as pd
import numpy as np

def detect_time_column(df):
    """Automatically detect the time column in a DataFrame."""
    # 1. Check for datetime types
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check for common headers
    common_headers = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_headers:
            return col

    # 3. Try parsing the first 10 rows
    for col in df.columns:
        # Exclude purely numeric columns
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10), errors='raise')
            return col
        except Exception:
            continue

    raise ValueError("Could not automatically detect time column.")

def align_data(lab_df, rt_df):
    """Align laboratory and real-time data using merge_asof."""
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    # Convert to datetime if not already
    if not pd.api.types.is_datetime64_any_dtype(lab_df[lab_time_col]):
        lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    if not pd.api.types.is_datetime64_any_dtype(rt_df[rt_time_col]):
        rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort by time
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Align data using backward fill
    aligned_df = pd.merge_asof(
        lab_df, rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    # Drop rows with NaNs introduced by the merge
    aligned_df = aligned_df.dropna().reset_index(drop=True)
    return aligned_df, lab_time_col

def split_and_select_features(df, target_col):
    """Split data into train/val/test and select features based on correlation."""
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    # Select only numeric columns for correlation
    numeric_train = train_df.select_dtypes(include=[np.number])

    # Exclude target column from features pool
    feature_cols_pool = [col for col in numeric_train.columns if col != target_col]

    selected_features = []
    for col in feature_cols_pool:
        corr = numeric_train[col].corr(numeric_train[target_col])
        if abs(corr) > 0.1:
            selected_features.append(col)

    if not selected_features:
        print("Warning: No features with |correlation| > 0.1 found. Using all numeric features.")
        selected_features = feature_cols_pool

    return train_df, val_df, test_df, selected_features
