import argparse
import pandas as pd
import numpy as np

def detect_time_column(df):
    """Detect the time column in a pandas DataFrame."""
    common_names = ['time', 'date', 'timestamp', '时间', '日期']

    # 1. Check for datetime dtype
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check for common substrings in column names
    for col in df.columns:
        col_lower = str(col).lower()
        if any(name in col_lower for name in common_names):
            # Try to convert to ensure it's a datetime column
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except Exception:
                continue

    # 3. Parse first 10 rows (excluding numeric columns)
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            # If successful, convert the whole column
            df[col] = pd.to_datetime(df[col])
            return col
        except Exception:
            continue

    raise ValueError("Could not automatically detect time column.")

def align_data(lab_data_file, rt_data_file, output_file):
    print(f"Reading laboratory data from {lab_data_file}...")
    lab_df = pd.read_excel(lab_data_file)

    print(f"Reading real-time data from {rt_data_file}...")
    rt_df = pd.read_excel(rt_data_file)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    print(f"Detected laboratory time column: '{lab_time_col}'")
    print(f"Detected real-time time column: '{rt_time_col}'")

    # Drop rows with NaT in time columns
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Ensure both time columns are datetime and sorted
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    print("Aligning data using merge_asof (backward direction)...")
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    print(f"Saving aligned data to {output_file}...")
    merged_df.to_excel(output_file, index=False)
    print("Done!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing tasks.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data .xlsx file")
    parser.add_argument("rt_data_file", help="Path to the real-time data .xlsx file")
    parser.add_argument("-o", "--output", dest="output_file", required=True, help="Path for the output aligned .xlsx file")

    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.output_file)
