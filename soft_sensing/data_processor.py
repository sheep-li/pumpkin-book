import pandas as pd

def find_time_column(df: pd.DataFrame) -> str:
    """
    Finds the time column in a dataframe by checking datetime types,
    common headers, and parsability.
    """
    # 1. Check for columns already in datetime format
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check for common time column headers
    common_names = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # 3. Check for >80% parsable datetime strings
    for col in df.columns:
        if df[col].dtype == object or df[col].dtype == 'string':
            non_nulls = df[col].dropna()
            if len(non_nulls) == 0:
                continue

            # try to parse a subset first for performance, if large
            parsed = pd.to_datetime(non_nulls, errors='coerce')
            success_rate = parsed.notnull().sum() / len(non_nulls)

            if success_rate > 0.8:
                return col

    raise ValueError("Could not automatically detect time column in dataframe.")

def align_data(lab_df: pd.DataFrame, rt_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aligns laboratory data (lab_df) and real-time data (rt_df) based on time.
    Uses pandas.merge_asof with direction='backward'.
    """
    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    # Ensure time columns are datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col], errors='coerce')
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col], errors='coerce')

    # Drop rows with NaT in time column
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort by time
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Align using merge_asof
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    # Clean up resulting NaNs and reset index
    merged_df = merged_df.dropna().reset_index(drop=True)

    return merged_df
