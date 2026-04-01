import pandas as pd
import numpy as np

def detect_time_column(df):
    """
    Detects the time column in a DataFrame by checking for datetime data types
    or common headers.
    """
    common_time_headers = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']

    # Check for datetime data types
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check for common time headers
    for col in df.columns:
        if str(col).lower().strip() in common_time_headers:
            return col

    raise ValueError("Could not auto-detect a time column. Please ensure one exists.")

def load_and_align_data(lab_file, rt_file):
    """
    Reads laboratory and real-time data files, detects time columns,
    and aligns the data using pandas.merge_asof with direction='nearest'.
    The lab data acts as the base (left) dataframe.
    """
    # Load data
    df_lab = pd.read_excel(lab_file)
    df_rt = pd.read_excel(rt_file)

    # Detect time columns
    lab_time_col = detect_time_column(df_lab)
    rt_time_col = detect_time_column(df_rt)

    # Ensure time columns are datetime objects
    df_lab[lab_time_col] = pd.to_datetime(df_lab[lab_time_col])
    df_rt[rt_time_col] = pd.to_datetime(df_rt[rt_time_col])

    # Sort by time for merge_asof
    df_lab = df_lab.sort_values(by=lab_time_col).reset_index(drop=True)
    df_rt = df_rt.sort_values(by=rt_time_col).reset_index(drop=True)

    # Rename RT time column to match Lab time column for merging
    df_rt = df_rt.rename(columns={rt_time_col: lab_time_col})

    # Perform alignment
    df_merged = pd.merge_asof(
        df_lab,
        df_rt,
        on=lab_time_col,
        direction='nearest'
    )

    # Handle missing values using direct ffill and bfill
    df_merged = df_merged.ffill().bfill()

    return df_merged, lab_time_col

def sequential_split(df, target_col):
    """
    Splits the data sequentially into 70% training, 15% validation, and 15% testing sets.
    """
    n = len(df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    return train_df, val_df, test_df

def perform_feature_selection(train_df, target_col, time_col, threshold=0.1):
    """
    Strictly filters numeric columns and calculates Pearson correlation
    with the target variable on the training set. Only features with
    an absolute correlation > threshold are selected.
    """
    # Ensure target column is included in the processing
    numeric_df = train_df.select_dtypes(include=[np.number])

    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column '{target_col}' is not numeric or not found.")

    correlations = numeric_df.corrwith(numeric_df[target_col])

    # Exclude the target column itself from the selected features
    selected_features = []
    for feature, corr_value in correlations.items():
        if feature != target_col and abs(corr_value) > threshold:
            selected_features.append(feature)

    return selected_features
