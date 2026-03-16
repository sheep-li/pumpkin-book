import pandas as pd
import numpy as np

def load_data(filepath):
    """Load data from an excel file."""
    return pd.read_excel(filepath)

def detect_time_column(df):
    """Detect the time column in a dataframe."""
    time_keywords = ['time', 'date', '时间', '日期', 'timestamp']

    # 1. Check for datetime dtypes
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check column names based on keywords
    for col in df.columns:
        if any(keyword in str(col).lower() for keyword in time_keywords):
            # Try to convert to datetime
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except (ValueError, TypeError):
                continue

    raise ValueError("Could not detect time column in dataframe. Please ensure there is a column with datetime type or containing keywords like 'time', 'date', '时间', or '日期'.")

def align_data(lab_df, rt_df, lab_time_col, rt_time_col):
    """
    Align laboratory data and real-time data based on their time columns.
    Uses pandas.merge_asof with direction='nearest'.
    """
    # Ensure both dataframes are sorted by time, required by merge_asof
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # merge_asof expects the time columns to have the same name, or we specify left_on and right_on
    aligned_df = pd.merge_asof(
        left=lab_df,
        right=rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='nearest'
    )

    return aligned_df

def select_features(df, target_col, time_cols, threshold=0.1):
    """
    Select features based on Pearson correlation with the target variable.
    Ignores time columns and the target column itself.
    """
    # Drop time columns for correlation calculation
    feature_cols = [col for col in df.columns if col not in time_cols and col != target_col]

    # Calculate correlation matrix for numerical columns
    numerical_df = df[[target_col] + feature_cols].select_dtypes(include=[np.number])

    if target_col not in numerical_df.columns:
        raise ValueError(f"Target column '{target_col}' is not numeric and cannot be used for correlation.")

    correlations = numerical_df.corr()[target_col].drop(target_col)

    # Select features with absolute correlation above threshold
    selected_features = correlations[correlations.abs() >= threshold].index.tolist()

    # If no features selected, return all numerical features or those with highest correlation
    if not selected_features:
        print(f"Warning: No features found with absolute correlation >= {threshold}. Returning top 5 features.")
        selected_features = correlations.abs().nlargest(5).index.tolist()

    print(f"Selected {len(selected_features)} features based on correlation with {target_col}")

    return selected_features

def split_data(df, target_col, feature_cols, time_col=None):
    """
    Split time-series data sequentially into train (70%), validation (15%), and test (15%) sets.
    """
    if time_col and time_col in df.columns:
        df = df.sort_values(by=time_col).reset_index(drop=True)

    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    X = df[feature_cols].values
    y = df[target_col].values

    # Store indices for the test set to save predictions back later
    test_indices = df.index[val_end:]
    test_times = df[time_col].iloc[val_end:] if time_col else None

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    return {
        'train': (X_train, y_train),
        'val': (X_val, y_val),
        'test': (X_test, y_test),
        'test_meta': {
            'indices': test_indices,
            'times': test_times
        }
    }
