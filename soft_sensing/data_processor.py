import pandas as pd

def find_time_column(df):
    """Find the likely time column in a DataFrame."""
    # First, check for columns that are already datetime
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Second, check common column names
    common_names = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # If not found, raise an error
    raise ValueError("Could not automatically determine the time column. Please ensure it has a common name like 'time' or '日期'.")

def align_data(lab_data_path, rt_data_path):
    """
    Aligns laboratory data and real-time data using nearest timestamp.
    Laboratory data is the base (left) dataframe because it's sparse.
    """
    # Load data
    print(f"Loading lab data from {lab_data_path}...")
    df_lab = pd.read_excel(lab_data_path)
    print(f"Loading real-time data from {rt_data_path}...")
    df_rt = pd.read_excel(rt_data_path)

    # Identify time columns
    time_col_lab = find_time_column(df_lab)
    time_col_rt = find_time_column(df_rt)

    print(f"Detected lab data time column: '{time_col_lab}'")
    print(f"Detected real-time data time column: '{time_col_rt}'")

    # Convert to datetime if they aren't already
    if not pd.api.types.is_datetime64_any_dtype(df_lab[time_col_lab]):
        df_lab[time_col_lab] = pd.to_datetime(df_lab[time_col_lab])
    if not pd.api.types.is_datetime64_any_dtype(df_rt[time_col_rt]):
        df_rt[time_col_rt] = pd.to_datetime(df_rt[time_col_rt])

    # Sort by time column, which is required for merge_asof
    df_lab = df_lab.sort_values(by=time_col_lab)
    df_rt = df_rt.sort_values(by=time_col_rt)

    # We want a single 'time' column in the result, so rename rt time col if different
    if time_col_lab != time_col_rt:
        df_rt = df_rt.rename(columns={time_col_rt: time_col_lab})

    # Use lab data as base (left) because it contains the sparse target measurements.
    # We align the frequent real-time data (right) to the nearest lab data timestamp.
    print("Aligning data using nearest timestamps...")
    merged_df = pd.merge_asof(
        df_lab,
        df_rt,
        on=time_col_lab,
        direction='nearest'
    )

    return merged_df
