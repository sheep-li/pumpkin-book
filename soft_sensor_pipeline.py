import argparse
import pandas as pd
import numpy as np

def find_time_column(df):
    common_names = ['time', 'date', 'timestamp', 'datetime', '时间', '日期', '时间戳']

    # Check common headers first
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # Fallback: check non-numeric columns by parsing first 10 rows
    non_numeric_cols = df.select_dtypes(exclude=[np.number]).columns
    for col in non_numeric_cols:
        try:
            # Try to parse the first 10 valid rows
            sample = df[col].dropna().head(10)
            if not sample.empty:
                pd.to_datetime(sample)
                return col
        except Exception:
            continue

    raise ValueError("Could not automatically detect a time column in the dataset.")

def align_data(lab_file, rt_file, output_file):
    print(f"Reading laboratory data from {lab_file}...")
    lab_df = pd.read_excel(lab_file)

    print(f"Reading real-time data from {rt_file}...")
    rt_df = pd.read_excel(rt_file)

    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    print(f"Detected laboratory time column: '{lab_time_col}'")
    print(f"Detected real-time time column: '{rt_time_col}'")

    # Convert to datetime and coerce errors
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col], errors='coerce')
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col], errors='coerce')

    # Drop rows with NaNs in time columns
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort both dataframes by time column (required for merge_asof)
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Real-time columns to check for missing values after merge
    rt_cols_to_check = [col for col in rt_df.columns if col != rt_time_col]

    print("Aligning data using backward merge...")
    # Align real-time data to laboratory data using merge_asof
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    # Drop rows where no real-time data match was found
    if rt_cols_to_check:
        merged_df = merged_df.dropna(subset=rt_cols_to_check, how='all').reset_index(drop=True)
    else:
        merged_df = merged_df.reset_index(drop=True)

    print(f"Writing aligned data to {output_file}...")
    merged_df.to_excel(output_file, index=False)
    print("Done!")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data Excel file (.xlsx)")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file (.xlsx)")
    parser.add_argument("-o", "--output", dest="output_file", required=True, help="Path for the aligned output Excel file (.xlsx)")

    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.output_file)
