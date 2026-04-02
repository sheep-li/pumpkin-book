import pandas as pd
import numpy as np

def detect_time_column(df):
    """Detect the time column in a dataframe based on dtype or common names."""
    # Check for datetime dtype first
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check for common names
    common_names = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_names:
            # Try to convert it to datetime
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except Exception:
                pass
    return None

def align_data(lab_df, rt_df):
    """Align laboratory and real-time data based on nearest timestamps."""
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    if not lab_time_col or not rt_time_col:
        raise ValueError("Could not detect time column in one or both dataframes.")

    # Sort by time column, required by merge_asof
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Rename real-time time column to match lab time column for merging if they are different
    if lab_time_col != rt_time_col:
         rt_df = rt_df.rename(columns={rt_time_col: lab_time_col})

    # Merge using pandas.merge_asof
    # Laboratory data is base (left), real-time data is matched to it (right)
    merged_df = pd.merge_asof(lab_df, rt_df, on=lab_time_col, direction='nearest')

    # Store the actual time column name as an attribute or return it
    return merged_df, lab_time_col

def split_data(df):
    """Sequentially split time-series data into 70% train, 15% val, 15% test."""
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    return train_df, val_df, test_df

def feature_selection(train_df, target_col, threshold=0.1):
    """
    Select features based on Pearson correlation with the target variable.
    Must be done on training set to prevent data leakage.
    Returns the selected feature column names.
    """
    # Select only numeric columns
    numeric_df = train_df.select_dtypes(include=[np.number])

    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column '{target_col}' is not numeric or not in training data.")

    # Calculate correlations
    correlations = numeric_df.corr()[target_col].abs()

    # Select features with correlation > threshold (excluding the target itself)
    selected_features = correlations[(correlations > threshold) & (correlations.index != target_col)].index.tolist()

    return selected_features
