import pandas as pd
import argparse
import sys

def detect_time_column(df):
    common_names = ['time', 'date', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # Try parsing first 10 rows for non-numeric columns
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except:
            continue
    return None

def main():
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data for soft sensing.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data file (.xlsx)")
    parser.add_argument("rt_data_file", help="Path to the real-time data file (.xlsx)")
    parser.add_argument("-o", "--output_file", help="Path to the output file (.xlsx)", required=True)

    args = parser.parse_args()

    try:
        lab_df = pd.read_excel(args.lab_data_file)
        rt_df = pd.read_excel(args.rt_data_file)
    except Exception as e:
        print(f"Error reading files: {e}")
        sys.exit(1)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    if not lab_time_col:
        print("Could not detect time column in laboratory data.")
        sys.exit(1)
    if not rt_time_col:
        print("Could not detect time column in real-time data.")
        sys.exit(1)

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    merged_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='backward')
    merged_df = merged_df.dropna().reset_index(drop=True)

    try:
        merged_df.to_excel(args.output_file, index=False)
        print(f"Successfully aligned data and saved to {args.output_file}")
    except Exception as e:
        print(f"Error saving output file: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
