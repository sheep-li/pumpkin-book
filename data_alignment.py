import argparse
import pandas as pd
import sys

def find_time_column(df):
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # Try parsing first 10 rows for non-numeric columns
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            try:
                pd.to_datetime(df[col].head(10))
                return col
            except Exception:
                continue
    return None

def main():
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing.")
    parser.add_argument('lab_data_file', help="Path to the laboratory data .xlsx file")
    parser.add_argument('rt_data_file', help="Path to the real-time data .xlsx file")
    parser.add_argument('-o', '--output', required=True, dest='output_file', help="Path to the output .xlsx file")
    args = parser.parse_args()

    try:
        lab_df = pd.read_excel(args.lab_data_file)
        rt_df = pd.read_excel(args.rt_data_file)
    except Exception as e:
        print(f"Error reading Excel files: {e}")
        sys.exit(1)

    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    if not lab_time_col:
        print("Could not detect time column in laboratory data.")
        sys.exit(1)
    if not rt_time_col:
        print("Could not detect time column in real-time data.")
        sys.exit(1)

    print(f"Lab time column detected: {lab_time_col}")
    print(f"Real-time time column detected: {rt_time_col}")

    # Convert to datetime and drop NaTs
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col], errors='coerce')
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col], errors='coerce')

    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort by time
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Perform alignment using merge_asof
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Find columns from rt_df that were merged
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]

    # Drop rows where ALL real-time data was missing
    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    try:
        merged_df.to_excel(args.output_file, index=False)
        print(f"Successfully aligned data and saved to {args.output_file}")
    except Exception as e:
        print(f"Error saving output file: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main()
