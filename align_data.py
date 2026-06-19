import argparse
import pandas as pd

def find_time_column(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    time_keywords = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if any(keyword in str(col).lower() for keyword in time_keywords):
            return col

    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except Exception:
            continue

    raise ValueError("Could not automatically detect time column.")

def align_data(lab_path, rt_path, output_path):
    print(f"Reading lab data from {lab_path}...")
    lab_df = pd.read_excel(lab_path)

    print(f"Reading real-time data from {rt_path}...")
    rt_df = pd.read_excel(rt_path)

    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    print(f"Detected lab time column: {lab_time_col}")
    print(f"Detected real-time time column: {rt_time_col}")

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(by=lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(by=rt_time_col)

    print("Aligning data...")
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Identify non-time columns from real-time data
    rt_non_time_cols = [c for c in rt_df.columns if c != rt_time_col]

    # Resolve names of real-time columns in the merged dataframe
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_non_time_cols]

    # Drop rows where all real-time variables are NA
    if rt_cols_in_merged:
        merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    print(f"Saving aligned data to {output_path}...")
    merged_df.to_excel(output_path, index=False)
    print("Done!")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data for soft sensing.")
    parser.add_argument("lab_data", help="Path to the laboratory data Excel file")
    parser.add_argument("rt_data", help="Path to the real-time data Excel file")
    parser.add_argument("-o", "--output", required=True, help="Path for the output Excel file")

    args = parser.parse_args()

    align_data(args.lab_data, args.rt_data, args.output)
