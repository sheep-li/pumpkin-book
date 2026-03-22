import argparse
import pandas as pd
import sys

def get_time_col(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check headers
    common_headers = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_headers:
            return col

    return None

def main():
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data")
    parser.add_argument("lab_data_file", help="Path to laboratory data file (.xlsx)")
    parser.add_argument("rt_data_file", help="Path to real-time data file (.xlsx)")
    parser.add_argument("target_col", nargs="?", help="Optional target column name", default=None)
    parser.add_argument("-o", "--output", dest="output_file", required=True, help="Path to output aligned data file (.xlsx)")

    args = parser.parse_args()

    try:
        df_lab = pd.read_excel(args.lab_data_file)
        df_rt = pd.read_excel(args.rt_data_file)
    except Exception as e:
        print(f"Error reading Excel files: {e}")
        sys.exit(1)

    lab_time_col = get_time_col(df_lab)
    rt_time_col = get_time_col(df_rt)

    if not lab_time_col:
        print("Could not detect time column in laboratory data.")
        sys.exit(1)
    if not rt_time_col:
        print("Could not detect time column in real-time data.")
        sys.exit(1)

    try:
        df_lab[lab_time_col] = pd.to_datetime(df_lab[lab_time_col])
        df_rt[rt_time_col] = pd.to_datetime(df_rt[rt_time_col])
    except Exception as e:
        print(f"Error converting to datetime: {e}")
        sys.exit(1)

    df_lab = df_lab.sort_values(lab_time_col)
    df_rt = df_rt.sort_values(rt_time_col)

    try:
        merged_df = pd.merge_asof(
            df_lab,
            df_rt,
            left_on=lab_time_col,
            right_on=rt_time_col,
            direction="nearest"
        )
    except Exception as e:
        print(f"Error aligning data: {e}")
        sys.exit(1)

    try:
        merged_df.to_excel(args.output_file, index=False)
        print(f"Successfully aligned data and saved to {args.output_file}")
    except Exception as e:
        print(f"Error saving to Excel file: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
