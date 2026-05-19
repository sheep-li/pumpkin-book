import argparse
import pandas as pd

def detect_time_column(df):
    common_headers = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in common_headers:
            return col

    # Exclude numeric column types beforehand to prevent incorrectly parsing simple integers
    non_numeric_cols = df.select_dtypes(exclude=['number']).columns
    for col in non_numeric_cols:
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except:
            pass
    return None

def main():
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing tasks.")
    parser.add_argument("lab_data", help="Path to laboratory data file (.xlsx)")
    parser.add_argument("rt_data", help="Path to real-time data file (.xlsx)")
    parser.add_argument("-o", "--output", default="aligned_data.xlsx", help="Output file path (.xlsx)")

    args = parser.parse_args()

    print(f"Reading lab data: {args.lab_data}")
    lab_df = pd.read_excel(args.lab_data)
    print(f"Reading real-time data: {args.rt_data}")
    rt_df = pd.read_excel(args.rt_data)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    if not lab_time_col:
        raise ValueError("Could not automatically detect time column in laboratory data.")
    if not rt_time_col:
        raise ValueError("Could not automatically detect time column in real-time data.")

    print(f"Detected lab time column: {lab_time_col}")
    print(f"Detected real-time time column: {rt_time_col}")

    # Convert to datetime and drop NaT
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort by time column to prevent merge_asof ValueErrors
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    print("Performing data alignment...")
    # Perform merge_asof
    aligned_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Determine columns from rt_df in the merged dataframe to check for unmatched rows
    rt_cols_to_check = []
    for col in rt_df.columns:
        if col == rt_time_col:
            continue
        if col in lab_df.columns:
            merged_col = f"{col}_rt"
        else:
            merged_col = col

        if merged_col in aligned_df.columns:
            rt_cols_to_check.append(merged_col)

    # Dynamically drop unmatched rows
    if len(rt_cols_to_check) > 0:
        aligned_df = aligned_df.dropna(subset=rt_cols_to_check, how='all')

    print(f"Exporting aligned data to: {args.output}")
    aligned_df.to_excel(args.output, index=False)
    print("Alignment complete!")

if __name__ == "__main__":
    main()
