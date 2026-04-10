import pandas as pd
import numpy as np

def select_features(train_df, target_col, threshold=0.1):
    """
    Selects features based on Pearson correlation with the target variable.
    Filters the dataset to include only numeric columns prior to computing correlation.
    Only features with an absolute correlation greater than the threshold are selected.

    Args:
        train_df: Training dataframe
        target_col: Name of the target variable column
        threshold: Absolute correlation threshold for selection

    Returns:
        List of selected feature column names.
    """
    # Strictly filter to include only numeric columns
    numeric_df = train_df.select_dtypes(include=[np.number])

    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column '{target_col}' must be numeric for correlation.")

    # Compute Pearson correlation with the target variable
    corr = numeric_df.corr(method='pearson')[target_col]

    # Drop the target column from the correlation series
    corr = corr.drop(labels=[target_col])

    # Filter based on threshold
    selected_features = corr[corr.abs() > threshold].index.tolist()

    return selected_features
