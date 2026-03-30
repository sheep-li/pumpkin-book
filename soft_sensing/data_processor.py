import pandas as pd

def find_time_column(df):
    """
    Detects the time column in a dataframe by checking for datetime dtypes
    or common header names.
    """
    # 1. Check for datetime dtypes
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check for common time column names
    time_keywords = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in time_keywords:
            return col

    raise ValueError(f"Could not find a valid time column in dataframe with columns: {df.columns}")

def align_data(lab_data_file, rt_data_file, output_file):
    """
    Aligns laboratory data and real-time data using pandas.merge_asof with direction='nearest'.
    Laboratory data acts as the base (left dataframe).
    """
    # Load data
    df_lab = pd.read_excel(lab_data_file)
    df_rt = pd.read_excel(rt_data_file)

    # Detect time columns
    lab_time_col = find_time_column(df_lab)
    rt_time_col = find_time_column(df_rt)

    # Ensure time columns are datetime objects
    df_lab[lab_time_col] = pd.to_datetime(df_lab[lab_time_col])
    df_rt[rt_time_col] = pd.to_datetime(df_rt[rt_time_col])

    # Sort dataframes by time column (required for merge_asof)
    df_lab = df_lab.sort_values(by=lab_time_col)
    df_rt = df_rt.sort_values(by=rt_time_col)

    # Merge using merge_asof with direction='nearest'
    # Laboratory data is the base (left)
    df_merged = pd.merge_asof(
        df_lab,
        df_rt,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='nearest',
        suffixes=('_lab', '_rt')
    )

    # Save to new excel file
    df_merged.to_excel(output_file, index=False)
    print(f"Successfully aligned data and saved to {output_file}")

    return df_merged
