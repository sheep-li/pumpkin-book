import pandas as pd
import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def find_timestamp_column(df: pd.DataFrame) -> str:
    """
    Find the timestamp column in a dataframe by checking column names
    for common keywords and data types.
    """
    keywords = ['time', 'timestamp', 'date', 'datetime', '时间']

    # 1. Check for datetime types first
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check column names
    for col in df.columns:
        col_lower = str(col).lower()
        if any(keyword in col_lower for keyword in keywords):
            # Try to convert to datetime to verify
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except Exception as e:
                logging.warning(f"Column '{col}' matches keyword but could not be parsed as datetime: {e}")

    raise ValueError("Could not automatically determine the timestamp column.")


def load_and_align_data(lab_file: str, realtime_file: str) -> pd.DataFrame:
    """
    Loads lab data and realtime data from xlsx, finds their timestamp columns,
    and aligns them using merge_asof backward matching.
    """
    logging.info(f"Loading lab data from {lab_file}...")
    df_lab = pd.read_excel(lab_file)
    lab_ts_col = find_timestamp_column(df_lab)
    logging.info(f"Detected lab timestamp column: {lab_ts_col}")

    logging.info(f"Loading realtime data from {realtime_file}...")
    df_realtime = pd.read_excel(realtime_file)
    realtime_ts_col = find_timestamp_column(df_realtime)
    logging.info(f"Detected realtime timestamp column: {realtime_ts_col}")

    # Ensure timestamps are sorted
    df_lab = df_lab.sort_values(by=lab_ts_col).reset_index(drop=True)
    df_realtime = df_realtime.sort_values(by=realtime_ts_col).reset_index(drop=True)

    # Rename timestamp column in realtime data to match lab data for merging
    if lab_ts_col != realtime_ts_col:
        df_realtime = df_realtime.rename(columns={realtime_ts_col: lab_ts_col})

    logging.info("Aligning data using backward direction...")
    # merge_asof: for each row in left (df_lab), find the closest row in right (df_realtime)
    # where the timestamp in right is <= timestamp in left
    aligned_df = pd.merge_asof(
        df_lab,
        df_realtime,
        on=lab_ts_col,
        direction='backward'
    )

    # Drop rows with NaN values resulting from merging (e.g. if lab data is earlier than any realtime data)
    aligned_df = aligned_df.dropna().reset_index(drop=True)
    logging.info(f"Aligned data has {len(aligned_df)} rows.")

    return aligned_df, lab_ts_col


def select_features(df: pd.DataFrame, target_col: str, ts_col: str, threshold: float = 0.1) -> list[str]:
    """
    Select features based on Pearson correlation with the target column.
    """
    logging.info(f"Selecting features for target '{target_col}' with correlation threshold {threshold}...")

    # Exclude timestamp and target column from correlation calculation
    feature_cols = [col for col in df.columns if col not in [ts_col, target_col] and pd.api.types.is_numeric_dtype(df[col])]

    if not feature_cols:
        logging.warning("No numeric features found for correlation calculation.")
        return []

    # Calculate correlation
    correlations = df[feature_cols].corrwith(df[target_col])

    # Select features above threshold
    selected_features = correlations[abs(correlations) >= threshold].index.tolist()

    logging.info(f"Selected {len(selected_features)} features out of {len(feature_cols)}.")
    logging.info(f"Selected features: {selected_features}")

    return selected_features
