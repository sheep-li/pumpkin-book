import pandas as pd

def detect_time_column(df):
    time_keywords = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']

    # Check by type first
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check by common headers
    for col in df.columns:
        if str(col).lower() in time_keywords:
            return col

    # Try parsing first 10 rows (excluding purely numeric columns)
    for col in df.select_dtypes(exclude=['number']).columns:
        try:
            pd.to_datetime(df[col].head(10), errors='raise')
            return col
        except:
            pass

    raise ValueError("Could not automatically detect the time column in the dataset.")

def align_data(lab_data_file, rt_data_file):
    # Load dataframes
    df_lab = pd.read_excel(lab_data_file)
    df_rt = pd.read_excel(rt_data_file)

    # Detect time columns
    lab_time_col = detect_time_column(df_lab)
    rt_time_col = detect_time_column(df_rt)

    # Drop rows with missing time values and convert to datetime
    df_lab = df_lab.dropna(subset=[lab_time_col]).copy()
    df_lab[lab_time_col] = pd.to_datetime(df_lab[lab_time_col])

    df_rt = df_rt.dropna(subset=[rt_time_col]).copy()
    df_rt[rt_time_col] = pd.to_datetime(df_rt[rt_time_col])

    # Sort dataframes by time before merging
    df_lab = df_lab.sort_values(by=lab_time_col)
    df_rt = df_rt.sort_values(by=rt_time_col)

    # Merge using merge_asof with backward direction
    merged_df = pd.merge_asof(
        df_lab,
        df_rt,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    # Clean up the merged dataframe
    merged_df = merged_df.dropna().reset_index(drop=True)

    return merged_df
