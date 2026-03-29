import pandas as pd

def detect_time_column(df: pd.DataFrame) -> str:
    """Detect the time column based on common names or datetime dtype."""
    common_names = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']

    # 1. Check for string matches (case insensitive)
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # 2. Check for datetime dtype
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # If not found, raise an error
    raise ValueError("Could not automatically detect a time column. "
                     "Please ensure there is a column named 'time', 'date', '时间', '日期', 'timestamp', 'datetime', "
                     "or a column with datetime type.")

def align_data(lab_file: str, rt_file: str, output_file: str) -> None:
    """
    Align laboratory data and real-time data based on time using merge_asof.
    """
    print(f"Reading lab data from {lab_file}...")
    try:
        df_lab = pd.read_excel(lab_file)
    except Exception as e:
        raise ValueError(f"Error reading {lab_file}: {e}")

    print(f"Reading real-time data from {rt_file}...")
    try:
        df_rt = pd.read_excel(rt_file)
    except Exception as e:
        raise ValueError(f"Error reading {rt_file}: {e}")

    # Detect time columns
    lab_time_col = detect_time_column(df_lab)
    rt_time_col = detect_time_column(df_rt)

    print(f"Detected lab time column: '{lab_time_col}'")
    print(f"Detected real-time time column: '{rt_time_col}'")

    # Ensure time columns are datetime
    df_lab[lab_time_col] = pd.to_datetime(df_lab[lab_time_col])
    df_rt[rt_time_col] = pd.to_datetime(df_rt[rt_time_col])

    # Optional: rename time column in right df to match left if they differ
    if lab_time_col != rt_time_col:
        df_rt = df_rt.rename(columns={rt_time_col: lab_time_col})
        rt_time_col = lab_time_col

    # Sort by time for merge_asof
    df_lab = df_lab.sort_values(by=lab_time_col).reset_index(drop=True)
    df_rt = df_rt.sort_values(by=rt_time_col).reset_index(drop=True)

    print(f"Aligning data using nearest timestamps...")
    # Perform merge_asof
    # Laboratory data is the base (left) because it contains sparse target measurements.
    aligned_df = pd.merge_asof(
        left=df_lab,
        right=df_rt,
        on=lab_time_col,
        direction='nearest'
    )

    print(f"Alignment complete. Saving to {output_file}...")

    # If a target col is given, output multiple sheets, else just 'Aligned_Data'
    # The memory instruction says: "When a target column is provided to the soft sensing pipeline (soft_sensing/main.py), it outputs a multi-sheet Excel file containing 'Aligned_Data', 'Predictions', and 'Metrics' sheets."
    # For now, just write Aligned_Data.
    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        aligned_df.to_excel(writer, sheet_name='Aligned_Data', index=False)

    print("Done!")
