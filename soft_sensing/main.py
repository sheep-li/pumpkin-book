import argparse
import pandas as pd
import sys

def parse_args():
    parser = argparse.ArgumentParser(description="Soft sensing data alignment tool. Aligns laboratory data and real-time data based on timestamps.")
    parser.add_argument("lab_data", help="Path to the laboratory data .xlsx file.")
    parser.add_argument("rt_data", help="Path to the real-time data .xlsx file.")
    parser.add_argument("target_col", nargs="?", default=None, help="Optional target column name.")
    parser.add_argument("-o", "--output", required=True, help="Path to the output .xlsx file.")
    return parser.parse_args()

def find_time_column(df, name_hints=None):
    if name_hints is None:
        name_hints = ['time', 'date', '时间', '日期']

    # 1. Check for common column names
    for col in df.columns:
        col_str = str(col).lower()
        if any(hint in col_str for hint in name_hints):
            return col

    # 2. Check for datetime types
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 3. Try parsing strings to datetime as a fallback
    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                # Attempt to parse the first non-null value
                first_val = df[col].dropna().iloc[0]
                pd.to_datetime(first_val)
                return col
            except (ValueError, TypeError, IndexError):
                continue

    return None

def main():
    args = parse_args()

    try:
        lab_df = pd.read_excel(args.lab_data)
        rt_df = pd.read_excel(args.rt_data)
    except Exception as e:
        print(f"Error reading Excel files: {e}")
        sys.exit(1)

    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    if lab_time_col is None:
        print("Error: Could not automatically detect a time column in the laboratory data file.")
        sys.exit(1)
    if rt_time_col is None:
        print("Error: Could not automatically detect a time column in the real-time data file.")
        sys.exit(1)

    print(f"Detected laboratory time column: '{lab_time_col}'")
    print(f"Detected real-time time column: '{rt_time_col}'")

    # Convert time columns to datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Rename RT time column to match lab time column for merging
    if rt_time_col != lab_time_col:
        rt_df = rt_df.rename(columns={rt_time_col: lab_time_col})

    # Sort dataframes by time, which is required for merge_asof
    lab_df = lab_df.sort_values(by=lab_time_col).reset_index(drop=True)
    rt_df = rt_df.sort_values(by=lab_time_col).reset_index(drop=True)

    # Align real-time data to laboratory data using merge_asof
    print("Aligning data using nearest timestamps...")
    try:
        aligned_df = pd.merge_asof(
            lab_df,
            rt_df,
            on=lab_time_col,
            direction='nearest'
        )
    except Exception as e:
        print(f"Error during merge_asof: {e}")
        sys.exit(1)

    # Save the result to the output file
    try:
        aligned_df.to_excel(args.output, index=False)
        print(f"Successfully aligned data and saved to: {args.output}")
    except Exception as e:
        print(f"Error saving output file: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
