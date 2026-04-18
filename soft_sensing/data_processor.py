import pandas as pd
import numpy as np

def detect_time_column(df):
    """
    Auto-detect the time column in a DataFrame based on dtype or common names.
    If multiple, returns the first found.
    """
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    common_names = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_names:
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except Exception:
                pass

    # Try parsing first 10 rows for object columns
    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                pd.to_datetime(df[col].head(10), errors='raise')
                df[col] = pd.to_datetime(df[col])
                return col
            except Exception:
                pass

    raise ValueError("Could not auto-detect a time column.")

def align_data(lab_df, rt_df):
    """
    Aligns laboratory and real-time data using merge_asof backward direction.
    Lab data is the left/base dataframe.
    """
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    # Sort by time before merge_asof
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Ensure types are datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    # Drop NaNs introduced by the merge and reset index
    merged_df = merged_df.dropna().reset_index(drop=True)
    return merged_df

def sequential_split(df, target_col):
    """
    Splits the dataframe sequentially into 70% train, 15% validation, 15% test.
    """
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    return train_df, val_df, test_df

def select_features(train_df, target_col, threshold=0.1):
    """
    Selects numerical features based on Pearson correlation with the target column.
    """
    numeric_df = train_df.select_dtypes(include=[np.number])
    if target_col not in numeric_df.columns:
        # It's possible target_col was dropped or not numeric; try to cast it
        numeric_df[target_col] = pd.to_numeric(train_df[target_col], errors='coerce')
        numeric_df = numeric_df.dropna(subset=[target_col])

    correlations = numeric_df.corr(method='pearson')[target_col].abs()

    # Drop the target column from features
    correlations = correlations.drop(target_col, errors='ignore')

    selected_features = correlations[correlations > threshold].index.tolist()
    return selected_features
