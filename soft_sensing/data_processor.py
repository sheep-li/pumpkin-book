import pandas as pd
import numpy as np

def align_data(lab_data_path, rt_data_path, target_col):
    """
    Aligns laboratory data with real-time data using pandas.merge_asof.

    Args:
        lab_data_path (str): Path to laboratory data .xlsx file.
        rt_data_path (str): Path to real-time data .xlsx file.
        target_col (str): The column name representing the target variable in lab data.

    Returns:
        pd.DataFrame: The aligned and merged dataframe.
    """
    lab_df = pd.read_excel(lab_data_path)
    rt_df = pd.read_excel(rt_data_path)

    # Detect time column
    def find_time_col(df):
        common_names = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
        for col in df.columns:
            if col.lower() in common_names:
                return col
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                return col
        # Try parsing first 10 rows
        for col in df.columns:
            try:
                pd.to_datetime(df[col].head(10), errors='raise')
                return col
            except Exception:
                pass
        raise ValueError("Could not automatically detect time column")

    lab_time_col = find_time_col(lab_df)
    rt_time_col = find_time_col(rt_df)

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Use merge_asof backwards
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    merged_df = merged_df.dropna().reset_index(drop=True)
    return merged_df, lab_time_col, rt_time_col

def feature_selection(df, target_col, time_col_lab, time_col_rt):
    """
    Performs feature selection based on Pearson correlation.

    Args:
        df (pd.DataFrame): The merged dataframe.
        target_col (str): The target column.

    Returns:
        list: Selected features.
    """
    numeric_df = df.select_dtypes(include=[np.number])
    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column '{target_col}' is not numeric or not in dataframe.")

    corr = numeric_df.corr()[target_col]

    # Exclude time cols or target col
    selected_features = []
    for col, val in corr.items():
        if col != target_col and col not in [time_col_lab, time_col_rt] and abs(val) > 0.1:
            selected_features.append(col)

    return selected_features
