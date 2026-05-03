import argparse
import pandas as pd
import numpy as np
import sys
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def find_time_column(df, filename=""):
    # Common headers for time columns
    time_keywords = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in time_keywords:
            return col

    # Try parsing the first few rows if no obvious header
    for col in df.columns:
        if df[col].dtype in [np.float64, np.int64]:
            continue # Exclude simple integers or floats
        try:
            pd.to_datetime(df[col].dropna().head(10))
            return col
        except Exception:
            pass

    raise ValueError(f"Could not automatically detect time column in {filename}.")

def align_data(lab_file, rt_file, output_file):
    logging.info(f"Loading lab data from {lab_file}")
    df_lab = pd.read_excel(lab_file)
    logging.info(f"Loading real-time data from {rt_file}")
    df_rt = pd.read_excel(rt_file)

    lab_time_col = find_time_column(df_lab, "lab_file")
    rt_time_col = find_time_column(df_rt, "rt_file")

    logging.info(f"Detected time column in lab data: '{lab_time_col}'")
    logging.info(f"Detected time column in real-time data: '{rt_time_col}'")

    # Drop NaNs in time columns
    df_lab = df_lab.dropna(subset=[lab_time_col])
    df_rt = df_rt.dropna(subset=[rt_time_col])

    # Convert to datetime
    df_lab[lab_time_col] = pd.to_datetime(df_lab[lab_time_col])
    df_rt[rt_time_col] = pd.to_datetime(df_rt[rt_time_col])

    # Sort dataframes by time
    df_lab = df_lab.sort_values(by=lab_time_col)
    df_rt = df_rt.sort_values(by=rt_time_col)

    # Perform alignment using merge_asof
    logging.info("Aligning data using merge_asof...")
    # Explicitly pass left_on and right_on parameters instead of renaming columns
    df_merged = pd.merge_asof(
        df_lab,
        df_rt,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Construct rt_cols_to_check accounting for the added _rt suffixes on overlapping columns
    overlapping_cols = set(df_lab.columns) & set(df_rt.columns) - {lab_time_col, rt_time_col}
    rt_cols_to_check = [col + '_rt' if col in overlapping_cols else col for col in df_rt.columns if col != rt_time_col]

    if not rt_cols_to_check:
        # If there are no real-time columns other than time, just output merged
        pass
    else:
        # Selectively remove rows where no match was found (i.e. all real-time columns are NaN)
        initial_len = len(df_merged)
        df_merged = df_merged.dropna(subset=rt_cols_to_check, how='all').reset_index(drop=True)
        dropped_len = initial_len - len(df_merged)
        if dropped_len > 0:
            logging.info(f"Dropped {dropped_len} rows where no real-time match was found.")

    logging.info(f"Saving aligned data to {output_file}")
    df_merged.to_excel(output_file, index=False)
    logging.info("Data alignment complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data .xlsx file")
    parser.add_argument("rt_data_file", help="Path to the real-time data .xlsx file")
    parser.add_argument("-o", "--output", dest="output_file", default="aligned_data.xlsx", help="Path to the output .xlsx file")

    args = parser.parse_args()

    try:
        align_data(args.lab_data_file, args.rt_data_file, args.output_file)
    except Exception as e:
        logging.error(f"Error during alignment: {e}")
        sys.exit(1)
