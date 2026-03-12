import argparse
import pandas as pd
import numpy as np

def find_time_column(df):
    # Check for datetime dtypes
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check for common headers
    time_keywords = ['time', 'date', '时间', 'timestamp']
    for col in df.columns:
        col_lower = str(col).lower()
        for kw in time_keywords:
            if kw in col_lower:
                return col
    return None

def align_data(lab_file, rt_file, output_file):
    print(f"Reading lab data from {lab_file}...")
    lab_df = pd.read_excel(lab_file)
    print(f"Reading real-time data from {rt_file}...")
    rt_df = pd.read_excel(rt_file)

    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    if not lab_time_col:
        raise ValueError("Could not find time column in lab data.")
    if not rt_time_col:
        raise ValueError("Could not find time column in real-time data.")

    print(f"Lab data time column: {lab_time_col}")
    print(f"Real-time data time column: {rt_time_col}")

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.sort_values(by=lab_time_col).dropna(subset=[lab_time_col])
    rt_df = rt_df.sort_values(by=rt_time_col).dropna(subset=[rt_time_col])

    # Make time columns consistent
    lab_df = lab_df.rename(columns={lab_time_col: 'Aligned_Time'})
    rt_df = rt_df.rename(columns={rt_time_col: 'Aligned_Time'})

    print("Aligning data using nearest timestamps...")
    merged_df = pd.merge_asof(lab_df, rt_df, on='Aligned_Time', direction='nearest')

    print(f"Saving aligned data to {output_file}...")
    merged_df.to_excel(output_file, index=False)
    print("Alignment completed successfully!")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Align lab data with real-time data for soft sensing tasks.")
    parser.add_argument("lab_data", help="Path to the laboratory data Excel file")
    parser.add_argument("rt_data", help="Path to the real-time data Excel file")
    parser.add_argument("-o", "--output", required=True, help="Path to the output Excel file")

    args = parser.parse_args()

    align_data(args.lab_data, args.rt_data, args.output)
