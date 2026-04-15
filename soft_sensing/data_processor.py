import pandas as pd

def find_time_column(df):
    """
    Attempt to find the time column in the dataframe.
    Looks for datetime type, common names, or columns that parse as datetime.
    """
    # 1. Check for explicit datetime types
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check for common time column names
    common_names = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_names:
            try:
                # Validate it can be converted
                pd.to_datetime(df[col].head(10), errors='raise')
                return col
            except Exception:
                pass

    # 3. Fallback: try parsing the first column, then all columns
    for col in df.columns:
        try:
            pd.to_datetime(df[col].head(10), errors='raise')
            return col
        except Exception:
            pass

    raise ValueError("Could not automatically detect time column.")

def align_data(lab_df, rt_df):
    """
    Align laboratory data (low frequency) with real-time data (high frequency).
    laboratory data is the base (left dataframe).
    """
    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    # Ensure time columns are datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort by time
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Use pandas merge_asof
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    # Drop any NaNs that might have been introduced
    merged_df = merged_df.dropna().reset_index(drop=True)

    return merged_df
