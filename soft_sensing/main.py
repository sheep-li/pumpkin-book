import pandas as pd
import argparse
import sys
import os

def find_time_column(df):
    time_keywords = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in time_keywords:
            return col

    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    return None

def align_data(lab_df, rt_df):
    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    if not lab_time_col:
        raise ValueError("Could not automatically identify the time column in the laboratory data.")
    if not rt_time_col:
        raise ValueError("Could not automatically identify the time column in the real-time data.")

    print(f"Using '{lab_time_col}' as time column for laboratory data.")
    print(f"Using '{rt_time_col}' as time column for real-time data.")

    lab_df = lab_df.copy()
    rt_df = rt_df.copy()

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    aligned_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='nearest',
        suffixes=('_lab', '_rt')
    )

    return aligned_df

def main():
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data Excel file")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file")
    parser.add_argument("target_col", nargs='?', help="Optional target column", default=None)
    parser.add_argument("-o", "--output", required=True, help="Path to the output Excel file")

    args = parser.parse_args()

    print(f"Reading lab data from {args.lab_data_file}...")
    try:
        lab_df = pd.read_excel(args.lab_data_file)
    except Exception as e:
        print(f"Error reading lab data: {e}")
        sys.exit(1)

    print(f"Reading real-time data from {args.rt_data_file}...")
    try:
        rt_df = pd.read_excel(args.rt_data_file)
    except Exception as e:
        print(f"Error reading real-time data: {e}")
        sys.exit(1)

    try:
        aligned_df = align_data(lab_df, rt_df)
    except Exception as e:
        print(f"Error during alignment: {e}")
        sys.exit(1)

    print(f"Saving aligned data to {args.output}...")

    try:
        if args.target_col:
            with pd.ExcelWriter(args.output, engine='openpyxl') as writer:
                aligned_df.to_excel(writer, sheet_name='Aligned_Data', index=False)
                pd.DataFrame().to_excel(writer, sheet_name='Predictions', index=False)
                pd.DataFrame().to_excel(writer, sheet_name='Metrics', index=False)
        else:
            aligned_df.to_excel(args.output, index=False)

        print("Done!")
    except Exception as e:
        print(f"Error saving file: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
