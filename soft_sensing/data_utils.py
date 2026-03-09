import pandas as pd
import numpy as np

def load_and_align_data(lab_file: str, rt_file: str):
    """
    Loads lab and real-time data from xlsx files.
    Identifies the timestamp column automatically.
    Aligns the lab and real-time data based on the timestamp.
    """
    try:
        lab_df = pd.read_excel(lab_file)
        rt_df = pd.read_excel(rt_file)
    except Exception as e:
        print(f"Error reading excel files: {e}")
        raise

    lab_time_col = _find_time_column(lab_df)
    rt_time_col = _find_time_column(rt_df)

    if not lab_time_col or not rt_time_col:
         raise ValueError("Could not find a datetime column in one or both datasets.")

    # Sort both by time
    lab_df = lab_df.sort_values(by=lab_time_col).reset_index(drop=True)
    rt_df = rt_df.sort_values(by=rt_time_col).reset_index(drop=True)

    # Perform nearest alignment
    # merge_asof requires the join keys to be sorted
    aligned_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='nearest'
    )

    # Optionally remove the right time column if it's different name to avoid clutter
    if lab_time_col != rt_time_col:
        aligned_df = aligned_df.drop(columns=[rt_time_col])

    return aligned_df, lab_time_col

def _find_time_column(df):
    """Finds a column with datetime type."""
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
    # If not found, try to convert columns to datetime to see if they fit
    for col in df.columns:
         try:
             df[col] = pd.to_datetime(df[col])
             return col
         except Exception:
             continue
    return None

def select_features(df: pd.DataFrame, target_col: str, threshold: float = 0.1):
    """
    Selects features based on their correlation with the target column.
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataframe.")

    # Calculate correlations
    # Filter only numeric columns
    numeric_df = df.select_dtypes(include=[np.number])
    if target_col not in numeric_df.columns:
         raise ValueError(f"Target column '{target_col}' must be numeric.")

    correlations = numeric_df.corr()[target_col].abs()

    # Select features above threshold (excluding the target itself)
    selected_features = correlations[correlations > threshold].index.tolist()
    if target_col in selected_features:
        selected_features.remove(target_col)

    return selected_features

def split_data(df: pd.DataFrame, target_col: str, time_col: str, selected_features: list,
               train_ratio=0.7, val_ratio=0.15):
    """
    Chronologically splits data into train, val, test sets.
    """
    df = df.sort_values(by=time_col).reset_index(drop=True)

    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values

    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values

    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    return (X_train, y_train), (X_val, y_val), (X_test, y_test), test_df[time_col].values
