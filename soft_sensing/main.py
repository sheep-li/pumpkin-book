import argparse
import pandas as pd
import numpy as np

def find_time_column(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    common_headers = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_headers:
            return col

    return None

def main():
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing tasks.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data Excel file (.xlsx)")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file (.xlsx)")
    parser.add_argument("target_col", nargs='?', default=None, help="Optional target column name")
    parser.add_argument("-o", "--output", dest="output_file", required=True, help="Path to the output aligned Excel file (.xlsx)")

    args = parser.parse_args()

    print(f"Reading laboratory data from {args.lab_data_file}...")
    try:
        lab_df = pd.read_excel(args.lab_data_file)
    except Exception as e:
        print(f"Error reading {args.lab_data_file}: {e}")
        return

    print(f"Reading real-time data from {args.rt_data_file}...")
    try:
        rt_df = pd.read_excel(args.rt_data_file)
    except Exception as e:
        print(f"Error reading {args.rt_data_file}: {e}")
        return

    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    if not lab_time_col:
        print("Error: Could not identify time column in laboratory data.")
        return
    if not rt_time_col:
        print("Error: Could not identify time column in real-time data.")
        return

    print(f"Identified laboratory time column: '{lab_time_col}'")
    print(f"Identified real-time time column: '{rt_time_col}'")

    if not pd.api.types.is_datetime64_any_dtype(lab_df[lab_time_col]):
        lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    if not pd.api.types.is_datetime64_any_dtype(rt_df[rt_time_col]):
        rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.sort_values(by=lab_time_col).dropna(subset=[lab_time_col]).reset_index(drop=True)
    rt_df = rt_df.sort_values(by=rt_time_col).dropna(subset=[rt_time_col]).reset_index(drop=True)

    print("Aligning data using nearest timestamps...")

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
        print(f"Error during alignment: {e}")
        return

    print(f"Saving aligned data to {args.output_file}...")
    try:
        aligned_df.to_excel(args.output_file, index=False)
        print("Data alignment and save completed successfully!")
    except Exception as e:
        print(f"Error saving to {args.output_file}: {e}")
        return

if __name__ == "__main__":
    main()
