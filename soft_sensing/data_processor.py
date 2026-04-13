import pandas as pd
import numpy as np

def find_time_column(df):
    """
    Automatically detects the time column based on dtype, common names, or parsing the first 10 rows.
    """
    # Check for datetime dtype
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check for common names
    common_names = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_names:
            try:
                pd.to_datetime(df[col].head(10), errors='raise')
                return col
            except (ValueError, TypeError):
                pass

    # Try parsing the first 10 rows
    for col in df.columns:
        try:
            pd.to_datetime(df[col].head(10), errors='raise')
            return col
        except (ValueError, TypeError):
            continue

    raise ValueError("Could not automatically detect the time column.")

def load_and_align_data(lab_path, rt_path):
    """
    Reads laboratory and real-time .xlsx files, aligns them using pandas.merge_asof.
    Uses direction='backward' to prevent future data leakage.
    Returns the aligned dataframe, and the name of the time column.
    """
    lab_df = pd.read_excel(lab_path)
    rt_df = pd.read_excel(rt_path)

    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    # Convert to datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort by time column prior to merging
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Align data, laboratory data is the base (left)
    merged_df = pd.merge_asof(
        lab_df, rt_df,
        left_on=lab_time_col, right_on=rt_time_col,
        direction='backward'
    )

    # Drop NaNs introduced by merge and reset index
    merged_df = merged_df.dropna().reset_index(drop=True)

    return merged_df, lab_time_col

def split_data(df, target_col):
    """
    Sequentially splits data into 70% training, 15% validation, and 15% testing sets.
    Filters for numeric columns, computes Pearson correlation with the target on training set,
    selects features with absolute correlation > 0.1, and applies this selection to all splits.
    """
    n = len(df)
    if n == 0:
        raise ValueError("Dataframe is empty after alignment and dropping NaNs.")

    train_end = int(0.7 * n)
    val_end = int(0.85 * n)

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    # Filter numeric columns
    numeric_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
    if target_col not in numeric_cols:
        raise ValueError(f"Target column '{target_col}' is not numeric.")

    # Compute Pearson correlation on training set
    correlations = train_df[numeric_cols].corr()[target_col]

    # Select features with absolute correlation > 0.1
    # Note: drop the target column from the features
    selected_features = correlations[correlations.abs() > 0.1].index.tolist()
    if target_col in selected_features:
        selected_features.remove(target_col)

    if not selected_features:
        raise ValueError("No features selected with absolute correlation > 0.1.")

    X_train = train_df[selected_features].values
    y_train = train_df[target_col].values
    X_val = val_df[selected_features].values
    y_val = val_df[target_col].values
    X_test = test_df[selected_features].values
    y_test = test_df[target_col].values

    return (X_train, y_train), (X_val, y_val), (X_test, y_test), selected_features, test_df
