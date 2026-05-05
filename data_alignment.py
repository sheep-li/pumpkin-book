import argparse
import pandas as pd
import sys

def detect_time_column(df, name_prefix=""):
    """
    Detect the time column in a DataFrame based on common headers
    or by parsing the first 10 rows.
    """
    common_headers = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in common_headers:
            return col

    # Try parsing first 10 rows for non-numeric columns
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except Exception:
            pass

    raise ValueError(f"Could not automatically detect time column in {name_prefix} DataFrame.")

def main():
    parser = argparse.ArgumentParser(description="Align lab and real-time data for soft sensing tasks.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data file (.xlsx)")
    parser.add_argument("rt_data_file", help="Path to the real-time data file (.xlsx)")
    parser.add_argument("-o", "--output", dest="output_file", required=True, help="Path to the output aligned file (.xlsx)")

    args = parser.parse_args()

    print(f"Loading lab data from {args.lab_data_file}...")
    try:
        lab_df = pd.read_excel(args.lab_data_file)
    except Exception as e:
        print(f"Error loading lab data: {e}")
        sys.exit(1)

    print(f"Loading real-time data from {args.rt_data_file}...")
    try:
        rt_df = pd.read_excel(args.rt_data_file)
    except Exception as e:
        print(f"Error loading real-time data: {e}")
        sys.exit(1)

    try:
        lab_time_col = detect_time_column(lab_df, "laboratory")
        print(f"Detected time column in lab data: '{lab_time_col}'")
        rt_time_col = detect_time_column(rt_df, "real-time")
        print(f"Detected time column in real-time data: '{rt_time_col}'")
    except ValueError as e:
        print(e)
        sys.exit(1)

    # Drop NaNs in time columns
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Ensure time columns are datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort dataframes by time column
    lab_df = lab_df.sort_values(by=lab_time_col).reset_index(drop=True)
    rt_df = rt_df.sort_values(by=rt_time_col).reset_index(drop=True)

    # Identify real-time columns to track for alignment checking later
    # Keep track of original rt columns excluding the time column
    original_rt_cols = [c for c in rt_df.columns if c != rt_time_col]

    print("Aligning data...")
    # Perform merge_asof
    aligned_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Construct rt_cols_to_check, accounting for suffixes added during merge
    rt_cols_to_check = []
    for col in original_rt_cols:
        if col in lab_df.columns and col != lab_time_col:
            rt_cols_to_check.append(col + '_rt')
        else:
            rt_cols_to_check.append(col)

    # Selectively remove rows where no match was found in rt data
    if rt_cols_to_check:
        aligned_df = aligned_df.dropna(subset=rt_cols_to_check, how='all').reset_index(drop=True)

    print(f"Saving aligned data to {args.output_file}...")
    try:
        aligned_df.to_excel(args.output_file, index=False)
        print("Done!")
    except Exception as e:
        print(f"Error saving output file: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
