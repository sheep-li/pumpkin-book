import pandas as pd

def find_time_column(df):
    """
    Finds the time column in a dataframe by checking common headers or parsing the first 10 rows.
    """
    common_names = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']

    # 1. Check if there's any column that is already datetime
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check common column names
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # 3. Try parsing the first 10 rows of each column
    for col in df.columns:
        # Avoid incorrectly parsing simple integers like 1, 2 as datetime
        if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_datetime64_any_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10), errors='raise')
            return col
        except Exception:
            continue

    return None

def align_data(lab_df, rt_df):
    """
    Aligns laboratory data with real-time data using backward merging.
    Laboratory data is the base (left dataframe).
    """
    # Find time columns
    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    if not lab_time_col:
        raise ValueError("Could not automatically detect time column in laboratory data.")
    if not rt_time_col:
        raise ValueError("Could not automatically detect time column in real-time data.")

    # Convert to datetime and sort
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Merge using merge_asof with direction='backward'
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    # Drop NaNs and reset index to prevent downstream ML crashes
    merged_df = merged_df.dropna().reset_index(drop=True)

    return merged_df
