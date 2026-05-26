import pandas as pd
import argparse
import sys

def detect_time_column(df):
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    # Check lowercase column names for common names
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # Try parsing first 10 rows
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except Exception:
            continue
    return None

def main():
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing.")
    parser.add_argument("lab_data_file", help="Path to the lab data (sparse) xlsx file.")
    parser.add_argument("rt_data_file", help="Path to the real-time data (dense) xlsx file.")
    parser.add_argument("-o", "--output", dest="output_file", required=True, help="Path to the output aligned xlsx file.")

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
        print("Error: Could not detect time column in laboratory data.")
        sys.exit(1)
    if not rt_time_col:
        print("Error: Could not detect time column in real-time data.")
        sys.exit(1)

    print(f"Detected time column in lab data: '{lab_time_col}'")
    print(f"Detected time column in real-time data: '{rt_time_col}'")

    # Convert time columns to datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col], errors='coerce')
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col], errors='coerce')

    # Drop rows with NaT in time column
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort dataframes by time column
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Track RT columns to check for dropping unmatched rows later
    # All columns in RT dataframe except the time column
    rt_cols = [col for col in rt_df.columns if col != rt_time_col]

    # Merge asof
    try:
        aligned_df = pd.merge_asof(
            lab_df,
            rt_df,
            left_on=lab_time_col,
            right_on=rt_time_col,
            direction='backward',
            suffixes=('', '_rt')
        )
    except Exception as e:
        print(f"Error during merge_asof: {e}")
        sys.exit(1)

    # Determine which RT columns actually ended up in the merged dataframe
    rt_cols_to_check = []
    for col in rt_cols:
        if col in aligned_df.columns:
            rt_cols_to_check.append(col)
        elif f"{col}_rt" in aligned_df.columns:
            rt_cols_to_check.append(f"{col}_rt")

    # Drop unmatched rows
    if len(rt_cols_to_check) > 0:
        aligned_df = aligned_df.dropna(subset=rt_cols_to_check, how='all')

    try:
        aligned_df.to_excel(args.output_file, index=False)
        print(f"Successfully aligned data and saved to {args.output_file}")
    except Exception as e:
        print(f"Error saving output file: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
