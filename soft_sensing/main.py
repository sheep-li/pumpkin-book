import argparse
import pandas as pd
import numpy as np

def find_time_column(df):
    """
    Finds the time column in a DataFrame based on dtype or common names.
    """
    # Check if any column is datetime
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check common headers
    common_names = ['time', 'date', '时间', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower().strip() in common_names:
            return col

    return None

def align_data(lab_file, rt_file, output_file, target_col=None):
    print(f"Reading {lab_file}...")
    lab_df = pd.read_excel(lab_file)
    print(f"Reading {rt_file}...")
    rt_df = pd.read_excel(rt_file)

    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    if not lab_time_col:
        # Fallback heuristic: check object type columns that might be dates
        for col in lab_df.columns:
            if lab_df[col].dtype == object:
                try:
                    pd.to_datetime(lab_df[col])
                    lab_time_col = col
                    break
                except (ValueError, TypeError):
                    pass
        if not lab_time_col:
            raise ValueError(f"Could not automatically detect time column in {lab_file}")

    if not rt_time_col:
        # Fallback heuristic
        for col in rt_df.columns:
            if rt_df[col].dtype == object:
                try:
                    pd.to_datetime(rt_df[col])
                    rt_time_col = col
                    break
                except (ValueError, TypeError):
                    pass
        if not rt_time_col:
            raise ValueError(f"Could not automatically detect time column in {rt_file}")

    print(f"Detected time column in lab data: '{lab_time_col}'")
    print(f"Detected time column in real-time data: '{rt_time_col}'")

    # Convert to datetime if not already
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort by time for merge_asof
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Merge asof
    print("Aligning data using nearest timestamps...")
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='nearest',
        suffixes=('_lab', '_rt')
    )

    # Output
    print(f"Saving combined data to {output_file}...")
    merged_df.to_excel(output_file, index=False)
    print("Done.")

def main():
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data from Excel files.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data Excel file")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file")
    parser.add_argument("target_col", nargs="?", default=None, help="Target column (optional)")
    parser.add_argument("-o", "--output", required=True, dest="output_file", help="Output Excel file")

    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.output_file, args.target_col)

if __name__ == "__main__":
    main()
