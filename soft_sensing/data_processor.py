import pandas as pd

def find_time_column(df):
    """
    Auto-detect the time column based on datetime data types, common headers, or by
    successfully parsing the first 10 rows using pd.to_datetime.
    """
    # 1. Check for datetime types
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check common headers
    common_headers = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower().strip() in common_headers:
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except Exception:
                pass

    # 3. Try parsing the first 10 rows
    for col in df.columns:
        try:
            pd.to_datetime(df[col].head(10), errors='raise')
            df[col] = pd.to_datetime(df[col])
            return col
        except Exception:
            continue

    raise ValueError("Could not auto-detect a time column in the dataframe.")

def align_data(lab_data_df, rt_data_df):
    """
    Align laboratory data and real-time data using pandas.merge_asof.
    Laboratory data is the base (left dataframe) containing sparse target measurements.
    Real-time data (right dataframe) is matched backwards in time.
    """
    lab_time_col = find_time_column(lab_data_df)
    rt_time_col = find_time_column(rt_data_df)

    # Sort both dataframes by their respective time columns
    lab_data_df = lab_data_df.sort_values(by=lab_time_col)
    rt_data_df = rt_data_df.sort_values(by=rt_time_col)

    # Convert to datetime if they aren't already
    lab_data_df[lab_time_col] = pd.to_datetime(lab_data_df[lab_time_col])
    rt_data_df[rt_time_col] = pd.to_datetime(rt_data_df[rt_time_col])

    # Merge asof backward
    # Pass left_on and right_on explicitly instead of renaming to avoid naming collisions
    merged_df = pd.merge_asof(
        lab_data_df,
        rt_data_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    # Drop NaNs introduced by the merge and reset index
    merged_df = merged_df.dropna().reset_index(drop=True)

    return merged_df
