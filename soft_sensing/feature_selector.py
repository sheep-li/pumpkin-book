import pandas as pd
import numpy as np

def select_features(train_df, target_col, threshold=0.1):
    """
    Selects features based on Pearson correlation with the target variable on the training set.
    Only numeric columns are considered.
    Features with absolute correlation > threshold are selected.
    """
    # Filter for numeric columns
    numeric_df = train_df.select_dtypes(include=[np.number])

    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column '{target_col}' must be numeric.")

    # Calculate Pearson correlation
    correlations = numeric_df.corr()[target_col].drop(target_col)

    # Select features with absolute correlation > threshold
    selected_features = correlations[correlations.abs() > threshold].index.tolist()

    return selected_features
