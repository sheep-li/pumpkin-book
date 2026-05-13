import pandas as pd
import argparse
import sys
from io import BytesIO

def detect_time_column(df):
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    # Check for exact matches
    for col in df.columns:
        if str(col).lower().strip() in common_names:
            return col

    # Check for partial matches
    for col in df.columns:
        for name in common_names:
            if name in str(col).lower().strip():
                return col

    # Fallback: try parsing the first few rows
    # Exclude numeric types first to prevent parsing simple integers
    cols_to_check = df.select_dtypes(exclude=['number']).columns
    for col in cols_to_check:
        try:
            pd.to_datetime(df[col].head(10), errors='raise')
            return col
        except (ValueError, TypeError):
            continue

    return None

def align_data(lab_file, rt_file, output_file):
    try:
        lab_df = pd.read_excel(lab_file)
        rt_df = pd.read_excel(rt_file)

        lab_time_col = detect_time_column(lab_df)
        rt_time_col = detect_time_column(rt_df)

        if lab_time_col is None:
            print(f"Error: Could not automatically detect a time column in the laboratory data file '{lab_file}'. Please ensure it contains a column named like 'time', 'date', 'timestamp', '时间', or '日期'.")
            sys.exit(1)

        if rt_time_col is None:
            print(f"Error: Could not automatically detect a time column in the real-time data file '{rt_file}'. Please ensure it contains a column named like 'time', 'date', 'timestamp', '时间', or '日期'.")
            sys.exit(1)

        print(f"Detected laboratory time column: '{lab_time_col}'")
        print(f"Detected real-time time column: '{rt_time_col}'")

        # Convert time columns to datetime
        lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
        rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

        # Drop rows with NaT in time columns
        lab_df = lab_df.dropna(subset=[lab_time_col])
        rt_df = rt_df.dropna(subset=[rt_time_col])

        # Sort both dataframes by their respective time columns (required for merge_asof)
        lab_df = lab_df.sort_values(by=lab_time_col)
        rt_df = rt_df.sort_values(by=rt_time_col)

        print("Sorting complete. Aligning data using merge_asof...")

        # Ensure we don't accidentally overwrite columns with the same name during merge,
        # unless it's the time column

        # Align data: lab_df as the base, rt_df matched backward
        aligned_df = pd.merge_asof(
            lab_df,
            rt_df,
            left_on=lab_time_col,
            right_on=rt_time_col,
            direction='backward',
            suffixes=('', '_rt')
        )

        # Drop rows where real-time data couldn't be matched
        # Exclude the time column when checking for NaNs in rt_cols
        rt_cols_to_check = [col for col in rt_df.columns if col != rt_time_col]
        # Adjust for possible suffixes added by merge_asof if names collide
        merged_rt_cols = []
        for col in rt_cols_to_check:
            if col in lab_df.columns and col != rt_time_col:
                merged_rt_cols.append(col + '_rt')
            else:
                merged_rt_cols.append(col)

        if len(merged_rt_cols) > 0:
            # We want to keep rows where at least *some* RT data was matched,
            # or you can enforce 'how=all' or 'how=any' depending on strictness.
            # Usually, merge_asof with backward direction matches the nearest previous row.
            # If no previous row exists (lab time is before the first rt time), it results in NaNs.
            # We drop these unmatched rows.
            aligned_df = aligned_df.dropna(subset=merged_rt_cols, how='all')

        print(f"Alignment complete. Saving to '{output_file}'...")
        aligned_df.to_excel(output_file, index=False)
        print(f"Successfully generated aligned data: {output_file} ({len(aligned_df)} rows)")

    except Exception as e:
        print(f"An error occurred: {str(e)}")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Data Alignment Tool. Aligns sparse laboratory data with frequent real-time data.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data Excel file (.xlsx)")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file (.xlsx)")
    parser.add_argument("-o", "--output", default="aligned_data.xlsx", help="Path to the output Excel file (default: aligned_data.xlsx)")

    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.output)

if __name__ == "__main__":
    main()
