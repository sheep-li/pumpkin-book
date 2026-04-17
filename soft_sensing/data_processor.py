import pandas as pd
import numpy as np

def detect_time_column(df):
    time_keywords = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in time_keywords:
            return col
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
    for col in df.columns:
        try:
            pd.to_datetime(df[col].head(10), errors='raise')
            return col
        except:
            continue
    return None

def load_and_align_data(lab_data_path, rt_data_path):
    # Load data
    lab_df = pd.read_excel(lab_data_path)
    rt_df = pd.read_excel(rt_data_path)

    # Detect time columns
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    if not lab_time_col or not rt_time_col:
        raise ValueError("Could not detect time columns in the datasets")

    # Convert to datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort by time
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Forward/backward fill for RT data internally if needed, but primarily we align
    rt_df = rt_df.ffill().bfill()

    # Align data: lab data is base (left), we match inexact timestamps from rt data (right) backward
    merged_df = pd.merge_asof(
        left=lab_df,
        right=rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    # Drop rows with NaNs introduced by merging and reset index
    merged_df = merged_df.dropna().reset_index(drop=True)

    return merged_df, lab_time_col

def feature_selection(df, target_col, time_col, train_ratio=0.7, threshold=0.1):
    n_samples = len(df)
    train_size = int(n_samples * train_ratio)
    train_df = df.iloc[:train_size]

    # Select numeric columns only
    numeric_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()

    if target_col not in numeric_cols:
        raise ValueError(f"Target column '{target_col}' must be numeric")

    # Compute Pearson correlation with the target variable using only training set
    correlations = train_df[numeric_cols].corr()[target_col]

    # Select features
    selected_features = correlations[correlations.abs() > threshold].index.tolist()

    # Ensure target and time are handled properly
    if target_col in selected_features:
        selected_features.remove(target_col)
    if time_col in selected_features:
        selected_features.remove(time_col)

    return selected_features
