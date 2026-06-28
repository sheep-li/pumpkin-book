import argparse
import pandas as pd
import numpy as np

def detect_time_col(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Try parsing strings to datetime if header has time indicators
    time_keywords = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if any(keyword in str(col).lower() for keyword in time_keywords):
            try:
                # Test first 10 rows to see if parseable
                pd.to_datetime(df[col].head(10))
                return col
            except:
                pass

    # Try parsing all string/object columns as a fallback
    for col in df.select_dtypes(include=['object', 'string']).columns:
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except:
            pass

    return None

def align_data(lab_file, rt_file, output_file):
    print(f"Loading lab data from {lab_file}...")
    lab_df = pd.read_excel(lab_file)
    print(f"Loading real-time data from {rt_file}...")
    rt_df = pd.read_excel(rt_file)

    lab_time_col = detect_time_col(lab_df)
    rt_time_col = detect_time_col(rt_df)

    if not lab_time_col:
        raise ValueError("Could not detect time column in laboratory data.")
    if not rt_time_col:
        raise ValueError("Could not detect time column in real-time data.")

    print(f"Lab time column detected: {lab_time_col}")
    print(f"Real-time time column detected: {rt_time_col}")

    # Convert time columns to datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Drop rows with NaT in time columns and sort
    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(by=lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(by=rt_time_col)

    print("Aligning data using backward merge_asof...")
    # Use merge_asof to align. Lab data is left (sparse), RT is right (dense).
    # We want the most recent RT data up to the lab timestamp.
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Optional: cleanup. The rt_time_col might be duplicated if names differ, or shadowed.
    # We'll forward fill / backward fill any missing values in the RT columns if needed,
    # but the instructions just say "拼接" (concatenate/merge).
    # Since it's a backward merge, there might be NaNs if no RT data exists before a lab sample.
    merged_df = merged_df.ffill().bfill()

    print(f"Saving aligned data to {output_file}...")
    merged_df.to_excel(output_file, index=False)
    print("Data alignment complete.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data for soft sensing.")
    parser.add_argument("lab_data", help="Path to the laboratory data .xlsx file")
    parser.add_argument("rt_data", help="Path to the real-time data .xlsx file")
    parser.add_argument("-o", "--output", default="aligned_output.xlsx", help="Path to the output .xlsx file")

    args = parser.parse_args()

    align_data(args.lab_data, args.rt_data, args.output)
