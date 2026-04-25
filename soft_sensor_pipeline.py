import argparse
import pandas as pd
import sys

def find_time_column(df, filename):
    # Try common names
    common_names = ['time', 'date', 'timestamp', 'datetime', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # Try parsing first 10 rows
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue # explicitly exclude numeric column types beforehand to prevent incorrectly parsing simple integers

        try:
            # Check if it can be parsed as datetime using the first 10 rows
            sample = df[col].dropna().head(10)
            if len(sample) > 0:
                pd.to_datetime(sample)
                return col
        except:
            continue

    print(f"Error: Could not automatically detect a time column in {filename}.", file=sys.stderr)
    sys.exit(1)

def load_and_detect(filepath):
    try:
        df = pd.read_excel(filepath)
    except Exception as e:
        print(f"Error reading {filepath}: {e}", file=sys.stderr)
        sys.exit(1)

    time_col = find_time_column(df, filepath)

    # Convert to datetime to be sure
    df[time_col] = pd.to_datetime(df[time_col])

    return df, time_col

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Data Alignment Pipeline")
    parser.add_argument('lab_data', type=str, help="Path to the laboratory data .xlsx file")
    parser.add_argument('rt_data', type=str, help="Path to the real-time data .xlsx file")
    parser.add_argument('-o', '--output', type=str, required=True, help="Path to the output aligned .xlsx file")

    args = parser.parse_args()

    print(f"Loading lab data from: {args.lab_data}")
    lab_df, lab_time_col = load_and_detect(args.lab_data)
    print(f"Found lab time column: {lab_time_col}")

    print(f"Loading RT data from: {args.rt_data}")
    rt_df, rt_time_col = load_and_detect(args.rt_data)
    print(f"Found RT time column: {rt_time_col}")

    # Core alignment logic
    # Sort dataframes by time column
    # Drop rows with NaN in time column and sort
    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(by=lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(by=rt_time_col)

    print("Aligning data...")
    # Merge using merge_asof
    # Laboratory data is base (left), right dataframe is RT data
    # direction='backward'
    try:
        aligned_df = pd.merge_asof(
            lab_df,
            rt_df,
            left_on=lab_time_col,
            right_on=rt_time_col,
            direction='backward'
        )
    except Exception as e:
        print(f"Error during alignment: {e}", file=sys.stderr)
        sys.exit(1)

    # Clean up: selectively remove rows where no merge match was found
    # Find a column from rt_df that is not the time column to check for NaNs
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]
    if rt_cols_to_check:
        aligned_df = aligned_df.dropna(subset=rt_cols_to_check, how='all').reset_index(drop=True)
    else:
        # Fallback if RT only had time column (rare)
        pass

    print(f"Saving aligned data to: {args.output}")
    try:
        aligned_df.to_excel(args.output, index=False)
        print("Done.")
    except Exception as e:
        print(f"Error saving output file: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
