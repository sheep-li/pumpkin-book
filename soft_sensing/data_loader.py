import pandas as pd
from datetime import timedelta

def load_data(filepath):
    """
    Loads an Excel file and attempts to identify the timestamp column.
    """
    try:
        df = pd.read_excel(filepath)
    except Exception as e:
        raise ValueError(f"Error reading file {filepath}: {e}")

    timestamp_col = None
    for col in df.columns:
        # Check if column name contains 'Time' or 'Date' (case-insensitive)
        if 'time' in col.lower() or 'date' in col.lower():
            timestamp_col = col
            break
        # Check if the column type is datetime
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            timestamp_col = col
            break

    if timestamp_col:
        # Ensure it's actually datetime objects
        df[timestamp_col] = pd.to_datetime(df[timestamp_col])
        df = df.sort_values(by=timestamp_col).reset_index(drop=True)
        return df, timestamp_col
    else:
        # If no explicit timestamp column, try to infer or ask user (simplified for now)
        # Check if the first column is numeric and monotonically increasing (maybe index?)
        # Or just use the first column if no better guess
        # For now, stick to the error but clarify
        raise ValueError(f"Could not identify a timestamp column in {filepath}. "
                         f"Please ensure a column with 'Time' or 'Date' in its name or datetime format exists.")

def align_data(process_df, lab_df, process_time_col, lab_time_col, tolerance=timedelta(minutes=15)):
    """
    Aligns high-frequency process data with low-frequency lab data using merge_asof.

    Args:
        process_df: DataFrame containing process data (high frequency).
        lab_df: DataFrame containing lab data (low frequency, target).
        process_time_col: Name of the timestamp column in process_df.
        lab_time_col: Name of the timestamp column in lab_df.
        tolerance: Time tolerance for looking backward/forward to find a match.

    Returns:
        Aligned DataFrame containing both features and target.
    """

    # Ensure both are sorted by time (merge_asof requires this)
    process_df = process_df.sort_values(by=process_time_col)
    lab_df = lab_df.sort_values(by=lab_time_col)

    # merge_asof performs a left join (or inner if we filter later) using the nearest key
    # direction='nearest' finds the closest timestamp
    # tolerance limits how far we look
    aligned_df = pd.merge_asof(
        lab_df,
        process_df,
        left_on=lab_time_col,
        right_on=process_time_col,
        direction='nearest',
        tolerance=tolerance
    )

    # Drop rows where no match was found (if any, due to tolerance)
    # The columns from process_df will be NaN if no match found
    # We check a column from process_df to see if it's NaN.
    # Let's pick the second column of process_df (assuming 1st is time)
    feature_check_col = process_df.columns[1] if len(process_df.columns) > 1 else process_df.columns[0]

    original_len = len(lab_df)
    aligned_df = aligned_df.dropna(subset=[feature_check_col])

    print(f"Alignment complete. Kept {len(aligned_df)}/{original_len} lab samples.")

    return aligned_df

def split_data(df, target_col, time_col=None, train_ratio=0.7, val_ratio=0.15):
    """
    Splits data into Train, Validation, and Test sets chronologically.

    Args:
        df: The aligned DataFrame.
        target_col: The name of the target variable column.
        time_col: The name of the timestamp column (used for sorting, then dropped).
        train_ratio: Proportion of data for training.
        val_ratio: Proportion of data for validation.

    Returns:
        X_train, y_train, X_val, y_val, X_test, y_test
    """
    if time_col:
        df = df.sort_values(by=time_col)
        # Drop timestamp columns as they are not features
        # Note: aligned_df might have both time columns (from lab and process) depending on how merge_asof works
        # Usually merge_asof keeps both if names are different.
        # We should drop all datetime columns for ML
        cols_to_drop = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
        data = df.drop(columns=cols_to_drop)
    else:
        data = df.copy()

    # Separate Features and Target
    X = data.drop(columns=[target_col])
    y = data[target_col]

    n = len(data)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    X_train = X.iloc[:n_train]
    y_train = y.iloc[:n_train]

    X_val = X.iloc[n_train : n_train + n_val]
    y_val = y.iloc[n_train : n_train + n_val]

    X_test = X.iloc[n_train + n_val:]
    y_test = y.iloc[n_train + n_val:]

    print(f"Data Split: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")

    return X_train, y_train, X_val, y_val, X_test, y_test

if __name__ == "__main__":
    # Test the loader
    print("Testing Data Loader...")
    p_df, p_time = load_data('soft_sensing/process_data.xlsx')
    l_df, l_time = load_data('soft_sensing/lab_data.xlsx')

    print(f"Process Time Col: {p_time}, Shape: {p_df.shape}")
    print(f"Lab Time Col: {l_time}, Shape: {l_df.shape}")

    aligned = align_data(p_df, l_df, p_time, l_time)
    print(f"Aligned Shape: {aligned.shape}")
    print(aligned.head())

    target = 'Y_target' # Known from mock generation
    X_tr, y_tr, X_v, y_v, X_te, y_te = split_data(aligned, target, time_col=l_time)
