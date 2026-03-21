import pandas as pd
import numpy as np
from typing import Tuple

def detect_time_column(df: pd.DataFrame) -> str:
    """Detects the time column in a dataframe."""
    time_keywords = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']

    # Check if any column is already a datetime type
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check column names
    for col in df.columns:
        if str(col).lower() in time_keywords:
            return col

    raise ValueError("Could not automatically detect time column.")

def load_and_align_data(lab_file: str, rt_file: str) -> pd.DataFrame:
    """Loads lab and real-time data from Excel files and aligns them."""
    lab_data = pd.read_excel(lab_file)
    rt_data = pd.read_excel(rt_file)

    lab_time_col = detect_time_column(lab_data)
    rt_time_col = detect_time_column(rt_data)

    # Ensure time columns are datetime
    lab_data[lab_time_col] = pd.to_datetime(lab_data[lab_time_col])
    rt_data[rt_time_col] = pd.to_datetime(rt_data[rt_time_col])

    # Sort by time for merge_asof
    lab_data = lab_data.sort_values(by=lab_time_col)
    rt_data = rt_data.sort_values(by=rt_time_col)

    # Rename RT time col to match lab time col to avoid two time columns
    rt_data = rt_data.rename(columns={rt_time_col: lab_time_col})

    # Merge using merge_asof
    merged_data = pd.merge_asof(
        left=lab_data,
        right=rt_data,
        on=lab_time_col,
        direction='nearest'
    )

    return merged_data

def select_features(df: pd.DataFrame, target_col: str, threshold: float = 0.1) -> list:
    """Selects features based on Pearson correlation with the target."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataframe.")

    # Strictly filter to include only numeric columns
    numeric_df = df.select_dtypes(include=[np.number])

    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column '{target_col}' must be numeric.")

    # Compute Pearson correlation
    correlations = numeric_df.corr(method='pearson')[target_col].abs()

    # Drop target column from features
    correlations = correlations.drop(index=target_col)

    # Select features above threshold
    selected_features = correlations[correlations >= threshold].index.tolist()

    return selected_features

def split_data(df: pd.DataFrame, target_col: str, feature_cols: list) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Splits data sequentially into 70% train, 15% validation, and 15% test."""
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    # Extract features and target
    X = df[feature_cols]
    y = df[target_col]

    # Sequential split
    X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
    X_val, y_val = X.iloc[train_end:val_end], y.iloc[train_end:val_end]
    X_test, y_test = X.iloc[val_end:], y.iloc[val_end:]

    return X_train, X_val, X_test, y_train, y_val, y_test
