import pandas as pd
import argparse
import sys

def find_time_column(df):
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    # Check for common names (case-insensitive)
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # If not found, try parsing the first 10 rows
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except Exception:
            continue

    return None

def align_data(lab_file, rt_file, output_file):
    try:
        lab_df = pd.read_excel(lab_file)
        rt_df = pd.read_excel(rt_file)
    except Exception as e:
        print(f"Error reading excel files: {e}")
        sys.exit(1)

    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    if lab_time_col is None:
        print(f"Could not automatically detect time column in laboratory data file: {lab_file}")
        sys.exit(1)
    if rt_time_col is None:
        print(f"Could not automatically detect time column in real-time data file: {rt_file}")
        sys.exit(1)

    print(f"Detected laboratory time column: '{lab_time_col}'")
    print(f"Detected real-time time column: '{rt_time_col}'")

    # Ensure time columns are datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort dataframes by time
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Perform the merge_asof
    aligned_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Identify real-time columns to check for missing values to drop unmatched rows
    rt_cols_to_check = [col for col in rt_df.columns if col != rt_time_col]
    if rt_time_col == lab_time_col:
        # If the time columns have the same name, merge_asof unifies them, so we just check the other columns
        # However, due to suffixes=('', '_rt'), rt_cols_to_check might have a '_rt' suffix if they share names with lab_cols
        pass # The names of rt_cols_to_check might have changed during merge if there were overlapping names

    actual_rt_cols_to_check = []
    for col in rt_cols_to_check:
        if col in aligned_df.columns:
            actual_rt_cols_to_check.append(col)
        elif f"{col}_rt" in aligned_df.columns:
            actual_rt_cols_to_check.append(f"{col}_rt")

    if len(actual_rt_cols_to_check) > 0:
        aligned_df = aligned_df.dropna(subset=actual_rt_cols_to_check, how='all')

    try:
        aligned_df.to_excel(output_file, index=False)
        print(f"Successfully aligned data and saved to {output_file}")
    except Exception as e:
        print(f"Error saving output file: {e}")
        sys.exit(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data Excel file (.xlsx)")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file (.xlsx)")
    parser.add_argument("-o", "--output", dest="output_file", default="aligned_data.xlsx", help="Path to the output Excel file (.xlsx)")

    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.output_file)
