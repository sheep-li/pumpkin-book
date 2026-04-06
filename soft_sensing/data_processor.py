import pandas as pd
import numpy as np

def detect_time_column(df):
    """
    Detects the time column in a DataFrame based on dtype, common headers, or parseability.
    """
    common_headers = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']

    # Check for datetime dtype
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check for common headers
    for col in df.columns:
        if str(col).lower() in common_headers:
            # Try to convert it
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except:
                pass

    # Check for parseability (>80% parseable)
    for col in df.columns:
        if df[col].dtype == 'object' or df[col].dtype.name == 'string':
            non_null_vals = df[col].dropna()
            if len(non_null_vals) == 0:
                continue
            parsed = pd.to_datetime(non_null_vals, errors='coerce')
            success_rate = parsed.notna().sum() / len(non_null_vals)
            if success_rate > 0.8:
                df[col] = pd.to_datetime(df[col], errors='coerce')
                return col

    raise ValueError("Could not detect a time column in the DataFrame.")

def align_data(lab_df, rt_df):
    """
    Aligns laboratory data (sparse) with real-time data (frequent) using merge_asof.
    """
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    # Sort by time columns
    lab_df = lab_df.sort_values(by=lab_time_col).copy()
    rt_df = rt_df.sort_values(by=rt_time_col).copy()

    # Use merge_asof with backward direction
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    # Drop the right time column if it's duplicated (usually merge_asof keeps left_on if different names)
    if lab_time_col != rt_time_col and rt_time_col in merged_df.columns:
        merged_df = merged_df.drop(columns=[rt_time_col])

    # Forward and backward fill
    merged_df = merged_df.ffill().bfill()

    return merged_df, lab_time_col

def split_data(df):
    """
    Splits the data sequentially into 70% train, 15% validation, and 15% test sets.
    """
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    return train_df, val_df, test_df

def feature_selection(train_df, val_df, test_df, target_col):
    """
    Selects features based on absolute Pearson correlation > 0.1 with the target variable
    on the training set. Applies the selection to train, val, and test sets.
    """
    # Strictly filter to include only numeric columns
    numeric_train_df = train_df.select_dtypes(include=[np.number])

    if target_col not in numeric_train_df.columns:
        raise ValueError(f"Target column '{target_col}' is not numeric or not found in training data.")

    correlations = numeric_train_df.corr()[target_col]

    # Select features with absolute correlation > 0.1
    # Include the target column itself even if correlation logic catches it
    selected_features = correlations[correlations.abs() > 0.1].index.tolist()

    if target_col not in selected_features:
        selected_features.append(target_col)

    return train_df[selected_features], val_df[selected_features], test_df[selected_features]
