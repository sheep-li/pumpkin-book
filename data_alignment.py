import argparse
import pandas as pd
import numpy as np

def find_time_column(df):
    time_keywords = ['time', 'date', 'timestamp', '时间', '日期']
    # Check column names first
    for col in df.columns:
        if str(col).lower() in time_keywords:
            return col

    # Try parsing first 10 rows
    for col in df.columns:
        # Skip explicitly numeric types to prevent parsing simple integers
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except:
            pass

    raise ValueError("Could not automatically detect time column.")

def align_data(lab_path, rt_path, output_path):
    # Read files
    lab_df = pd.read_excel(lab_path)
    rt_df = pd.read_excel(rt_path)

    # Detect time columns
    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    # Convert to datetime and drop NaNs in time column
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort dataframes by time column (required for merge_asof)
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Align data using backward merge
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Drop unmatched rows (rows where all rt columns are NaN)
    rt_cols = rt_df.columns.tolist()
    # if lab_time_col and rt_time_col are identical names, merge_asof drops right_on and keeps left_on.
    # if they are different, right_on might be preserved but might be suffixed if it clashes with another lab col,
    # or kept with its name if there's no clash but it's not overlapping.
    # To be safe, we dynamically check which columns actually come from rt_df in merged_df
    rt_cols_to_check = []
    for col in rt_cols:
        if col == rt_time_col:
            if rt_time_col == lab_time_col:
                continue # merge_asof drops right_on when identical to left_on
            elif f"{col}_rt" in merged_df.columns:
                rt_cols_to_check.append(f"{col}_rt")
            elif col in merged_df.columns:
                rt_cols_to_check.append(col)
        else:
            if col in lab_df.columns:
                if f"{col}_rt" in merged_df.columns:
                    rt_cols_to_check.append(f"{col}_rt")
            else:
                if col in merged_df.columns:
                    rt_cols_to_check.append(col)

    if rt_cols_to_check:
        merged_df = merged_df.dropna(subset=rt_cols_to_check, how='all')

    # Save to output file
    merged_df.to_excel(output_path, index=False)
    print(f"Successfully aligned data and saved to {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data for soft sensing.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data .xlsx file")
    parser.add_argument("rt_data_file", help="Path to the real-time data .xlsx file")
    parser.add_argument("-o", "--output", default="aligned_data.xlsx", dest="output_file", help="Path for the output .xlsx file")

    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.output_file)

if __name__ == "__main__":
    main()
