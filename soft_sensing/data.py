import pandas as pd
import numpy as np

def detect_time_column(df):
    """
    Detects the time column in a DataFrame based on standard keywords or datetime dtype.
    """
    # Check for datetime types
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check for keywords
    keywords = ['time', 'date', '时间', '日期', 'timestamp']
    for col in df.columns:
        col_lower = str(col).lower()
        if any(kw in col_lower for kw in keywords):
            # Attempt to convert to datetime to be sure
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except (ValueError, TypeError):
                continue

    raise ValueError("Could not automatically detect a time column.")

def align_data(lab_df, rt_df):
    """
    Aligns lab data and real-time data using pandas.merge_asof with direction='nearest'.
    Assumes lab_df is less frequent and rt_df is more frequent.
    """
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    # Ensure both are datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort by time
    lab_df = lab_df.sort_values(lab_time_col)
    rt_df = rt_df.sort_values(rt_time_col)

    # Merge using merge_asof
    aligned_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='nearest')

    # Drop the right time column if it has a different name
    if lab_time_col != rt_time_col:
        aligned_df = aligned_df.drop(columns=[rt_time_col])

    return aligned_df, lab_time_col

def select_variables(df, target_col, threshold=0.1, top_n=None):
    """
    Selects variables based on absolute correlation with the target variable.
    """
    # Select only numeric columns
    numeric_df = df.select_dtypes(include=[np.number])

    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column '{target_col}' not found or is not numeric.")

    correlations = numeric_df.corr()[target_col].abs().sort_values(ascending=False)

    # Remove target column from correlations
    correlations = correlations.drop(target_col)

    if top_n is not None:
        selected_features = correlations.head(top_n).index.tolist()
    else:
        selected_features = correlations[correlations > threshold].index.tolist()

    return selected_features

def split_data(df, target_col, selected_features, train_ratio=0.7, val_ratio=0.15):
    """
    Splits data sequentially into training, validation, and testing sets.
    """
    # Drop rows with NaN in features or target
    df = df.dropna(subset=selected_features + [target_col])

    X = df[selected_features].values
    y = df[target_col].values

    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    return (X_train, y_train), (X_val, y_val), (X_test, y_test), df.iloc[val_end:]
