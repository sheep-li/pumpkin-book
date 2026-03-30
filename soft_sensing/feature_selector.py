import pandas as pd
import numpy as np

def select_features(train_df, target_col, threshold=0.1):
    """
    Select features based on Pearson correlation with the target.
    Must be computed strictly on the training set to prevent data leakage.
    Returns list of selected feature columns.
    """
    # Filter for numeric columns
    numeric_df = train_df.select_dtypes(include=[np.number])

    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column '{target_col}' is not numeric or missing.")

    correlations = numeric_df.corr()[target_col].drop(target_col)
    selected_features = correlations[correlations.abs() > threshold].index.tolist()

    return selected_features
