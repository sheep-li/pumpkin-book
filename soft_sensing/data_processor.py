import pandas as pd

def detect_time_column(df: pd.DataFrame) -> str:
    """
    Detect the time column in a dataframe.
    Checks by dtype, common names, or parsing first 10 rows.
    """
    # Check by dtype
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check by common names
    common_names = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # Try parsing first 10 rows
    for col in df.columns:
        try:
            pd.to_datetime(df[col].head(10), errors='raise')
            return col
        except Exception:
            continue

    raise ValueError("Could not automatically detect time column.")

def align_data(lab_df: pd.DataFrame, rt_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aligns laboratory data (sparse) and real-time data (frequent) using merge_asof.
    """
    # Detect time columns
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    # Ensure they are datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort by time
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Align data
    # We use direction='backward' to prevent future data leakage
    # lab data is the base (left) dataframe
    merged_df = pd.merge_asof(
        left=lab_df,
        right=rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    # Drop NaNs introduced by the merge
    merged_df = merged_df.dropna().reset_index(drop=True)

    return merged_df
