import argparse
import pandas as pd
import sys

def detect_time_column(df):
    # Check common headers
    common_headers = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_headers:
            return col

    # Check datetime types
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Exclude numeric column types before trying to parse the first 10 rows
    non_numeric_cols = df.select_dtypes(exclude=['number']).columns

    for col in non_numeric_cols:
        try:
            # Try to parse first 10 rows as datetime
            pd.to_datetime(df[col].head(10), errors='raise')
            return col
        except Exception:
            continue

    raise ValueError("Could not detect a time column in the dataframe.")

def align_data(lab_file, rt_file, output_file):
    print(f"Loading lab data from {lab_file}...")
    df_lab = pd.read_excel(lab_file)

    print(f"Loading real-time data from {rt_file}...")
    df_rt = pd.read_excel(rt_file)

    lab_time_col = detect_time_column(df_lab)
    rt_time_col = detect_time_column(df_rt)

    print(f"Detected lab time column: {lab_time_col}")
    print(f"Detected real-time time column: {rt_time_col}")

    # Ensure time columns are datetime
    df_lab[lab_time_col] = pd.to_datetime(df_lab[lab_time_col])
    df_rt[rt_time_col] = pd.to_datetime(df_rt[rt_time_col])

    # Dataframes must be sorted by the time column prior to merging
    df_lab = df_lab.sort_values(by=lab_time_col)
    df_rt = df_rt.sort_values(by=rt_time_col)

    # Use pandas.merge_asof with direction='backward'
    print("Aligning data...")
    merged_df = pd.merge_asof(
        df_lab,
        df_rt,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    # Apply .dropna().reset_index(drop=True)
    merged_df = merged_df.dropna().reset_index(drop=True)

    print(f"Saving merged data to {output_file}...")
    merged_df.to_excel(output_file, index=False)
    print("Done!")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Align laboratory data with real-time data.')
    parser.add_argument('lab_data', help='Path to laboratory data xlsx file.')
    parser.add_argument('rt_data', help='Path to real-time data xlsx file.')
    parser.add_argument('-o', '--output', default='aligned_data.xlsx', help='Output file path.')

    args = parser.parse_args()

    try:
        align_data(args.lab_data, args.rt_data, args.output)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
