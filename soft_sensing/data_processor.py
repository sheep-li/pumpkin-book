import pandas as pd
import numpy as np
import warnings

def detect_time_column(df):
    """
    Detects the time column in a dataframe based on data types, common headers,
    or successful parsing of the first few rows.
    """
    # 1. Check for datetime dtype
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check for common header names
    common_names = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # 3. Try parsing the first 10 rows
    for col in df.columns:
        try:
            pd.to_datetime(df[col].head(10), errors='raise')
            return col
        except:
            continue

    raise ValueError("Could not automatically detect a time column.")

def align_data(lab_file, rt_file):
    """
    Loads and aligns lab data and real-time data from excel files.
    Lab data is the base (left dataframe).
    """
    try:
        lab_df = pd.read_excel(lab_file)
        rt_df = pd.read_excel(rt_file)
    except Exception as e:
        raise Exception(f"Error reading Excel files: {e}")

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    # Ensure time columns are datetime and sorted
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Merge asof
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    # Drop NaNs and reset index
    merged_df = merged_df.dropna().reset_index(drop=True)
    return merged_df, lab_time_col

def split_data(df, target_col):
    """
    Sequentially splits data into 70% train, 15% validation, and 15% test sets.
    """
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    return train_df, val_df, test_df

def select_features(train_df, target_col, time_col, threshold=0.1):
    """
    Selects numeric features with absolute Pearson correlation > threshold with the target.
    """
    # Select only numeric columns
    numeric_df = train_df.select_dtypes(include=[np.number])

    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column '{target_col}' must be numeric.")

    correlations = numeric_df.corr()[target_col].drop(target_col)
    selected_features = correlations[abs(correlations) > threshold].index.tolist()

    # Exclude time column if it got included somehow
    if time_col in selected_features:
        selected_features.remove(time_col)

    return selected_features
