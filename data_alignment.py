import argparse
import pandas as pd
import numpy as np

def detect_time_column(df):
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # Try parsing first 10 rows
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            sample = df[col].dropna().head(10)
            if not sample.empty:
                pd.to_datetime(sample)
                return col
        except Exception:
            pass
    raise ValueError("Could not automatically detect time column.")

def align_data(lab_path, rt_path, out_path):
    # Load data
    lab_df = pd.read_excel(lab_path)
    rt_df = pd.read_excel(rt_path)

    # Detect time columns
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    print(f"Detected laboratory time column: {lab_time_col}")
    print(f"Detected real-time time column: {rt_time_col}")

    # Convert to datetime and drop NaT
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col], errors='coerce')
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col], errors='coerce')

    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort by time column
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Perform merge_asof
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]

    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Resolve post-merge column names for rt_df to drop un-matched
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]

    # Drop rows where all real-time columns are NaN (meaning no match was found)
    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    # Save to Excel
    merged_df.to_excel(out_path, index=False)
    print(f"Data alignment complete. Saved to {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align laboratory data and real-time data for soft sensing tasks.")
    parser.add_argument("lab_data", help="Path to laboratory data Excel file")
    parser.add_argument("rt_data", help="Path to real-time data Excel file")
    parser.add_argument("-o", "--output", default="aligned_data.xlsx", help="Path to output Excel file")

    args = parser.parse_args()

    align_data(args.lab_data, args.rt_data, args.output)
