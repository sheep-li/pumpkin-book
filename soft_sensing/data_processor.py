import pandas as pd

def find_time_column(df):
    """
    Find the time column in a dataframe by checking datetime dtype,
    common headers, and parsing the first 10 rows.
    """
    # 1. Check for datetime dtype
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check for common headers
    common_headers = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_headers:
            return col

    # 3. Try parsing the first 10 rows
    for col in df.columns:
        if df[col].dtype == 'object' or df[col].dtype == 'string':
            try:
                # Try parsing first 10 rows
                pd.to_datetime(df[col].head(10), errors='raise')
                return col
            except Exception:
                continue

    raise ValueError("Could not automatically identify a time column in the dataset.")

def align_data(lab_path, rt_path):
    """
    Align laboratory data and real-time data using merge_asof with backward direction.
    Lab data is the base (left dataframe) containing sparse measurements.
    """
    # Read files
    df_lab = pd.read_excel(lab_path)
    df_rt = pd.read_excel(rt_path)

    # Find time columns
    time_col_lab = find_time_column(df_lab)
    time_col_rt = find_time_column(df_rt)

    # Convert to datetime if they aren't already
    df_lab[time_col_lab] = pd.to_datetime(df_lab[time_col_lab])
    df_rt[time_col_rt] = pd.to_datetime(df_rt[time_col_rt])

    # Sort dataframes by time column
    df_lab = df_lab.sort_values(by=time_col_lab)
    df_rt = df_rt.sort_values(by=time_col_rt)

    # Merge using merge_asof
    # We use direction='backward' to prevent future data leakage
    # Left on lab data (sparse base), right on rt data (frequent)
    df_merged = pd.merge_asof(
        df_lab,
        df_rt,
        left_on=time_col_lab,
        right_on=time_col_rt,
        direction='backward'
    )

    # Drop NaNs introduced by the merge and reset index
    df_merged = df_merged.dropna().reset_index(drop=True)

    return df_merged
