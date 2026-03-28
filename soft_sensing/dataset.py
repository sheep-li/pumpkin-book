import pandas as pd
import numpy as np

def split_data(df, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    Sequentially split data into training, validation, and test sets.
    """
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    return train_df, val_df, test_df

def feature_selection(train_df, target_col, time_col=None, threshold=0.1):
    """
    Select numeric features based on Pearson correlation with the target variable.
    """
    # Strictly filter for numeric columns
    numeric_df = train_df.select_dtypes(include=[np.number])

    # Exclude time column and target column if they are numeric
    cols_to_exclude = [target_col]
    if time_col and time_col in numeric_df.columns:
        cols_to_exclude.append(time_col)

    # Target column must be numeric for correlation
    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column '{target_col}' must be numeric for correlation analysis.")

    # Exclude time column from correlation calculation if it was numeric
    features_df = numeric_df.drop(columns=[c for c in cols_to_exclude if c != target_col and c in numeric_df.columns])

    # Calculate correlations
    correlations = features_df.corr()[target_col].drop(target_col)

    # Drop rows where correlation is NaN
    correlations = correlations.dropna()

    # Select features with absolute correlation > threshold
    selected_features = correlations[correlations.abs() > threshold].index.tolist()

    if not selected_features:
        # Fallback if no features meet the threshold
        print(f"Warning: No features with absolute correlation > {threshold}. Selecting top 5 features.")
        selected_features = correlations.abs().sort_values(ascending=False).head(5).index.tolist()

    return selected_features
