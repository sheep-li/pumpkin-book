import argparse
import pandas as pd
import numpy as np

def find_time_column(df):
    common_time_cols = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']

    # Check for common names first
    for col in df.columns:
        if str(col).lower() in common_time_cols:
            return col

    # Check for datetime types
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Try to convert string columns to datetime
    for col in df.columns:
        try:
            # check if at least some entries look like times
            # only attempt conversion if we think it's a string object type
            if df[col].dtype == 'object':
                sample = df[col].dropna().head(10)
                if len(sample) > 0:
                    pd.to_datetime(sample)
                    return col
        except Exception:
            continue

    return None

def main():
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data Excel file (.xlsx)")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file (.xlsx)")
    parser.add_argument("target_col", nargs='?', default=None, help="Optional target column name")
    parser.add_argument("-o", "--output", required=True, dest="output_file", help="Path to the output Excel file (.xlsx)")

    args = parser.parse_args()

    try:
        lab_df = pd.read_excel(args.lab_data_file)
        rt_df = pd.read_excel(args.rt_data_file)
    except Exception as e:
        print(f"Error reading input files: {e}")
        return

    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    if not lab_time_col:
        print("Could not detect time column in laboratory data.")
        return
    if not rt_time_col:
        print("Could not detect time column in real-time data.")
        return

    print(f"Detected laboratory time column: '{lab_time_col}'")
    print(f"Detected real-time time column: '{rt_time_col}'")

    # Ensure time columns are datetime
    try:
        lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
        rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])
    except Exception as e:
        print(f"Error converting time columns to datetime: {e}")
        return

    # Sort both dataframes by time column (required for merge_asof)
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # We want a single 'time' column in the output, let's rename them if they differ
    # But for merge_asof we'll use left_on and right_on
    try:
        aligned_df = pd.merge_asof(
            lab_df,
            rt_df,
            left_on=lab_time_col,
            right_on=rt_time_col,
            direction='nearest',
            suffixes=('_lab', '_rt')
        )
    except Exception as e:
        print(f"Error during data alignment: {e}")
        return

    print("Data alignment successful.")

    try:
        if args.target_col:
            # Need to output multi-sheet Excel
            with pd.ExcelWriter(args.output_file) as writer:
                aligned_df.to_excel(writer, sheet_name='Aligned_Data', index=False)

                # Create empty Predictions and Metrics sheets
                pd.DataFrame().to_excel(writer, sheet_name='Predictions', index=False)
                pd.DataFrame().to_excel(writer, sheet_name='Metrics', index=False)
            print(f"Saved aligned data with multi-sheet format to {args.output_file}")
        else:
            # Just save a single sheet if no target_col
            aligned_df.to_excel(args.output_file, index=False)
            print(f"Saved aligned data to {args.output_file}")
    except Exception as e:
        print(f"Error saving output file: {e}")
        return

if __name__ == "__main__":
    main()
