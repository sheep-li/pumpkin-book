import argparse
import pandas as pd
import sys

def find_time_column(df):
    keywords = ['time', 'timestamp', 'date', 'datetime', '时间']

    # Check for keyword in column names
    for col in df.columns:
        if any(keyword in str(col).lower() for keyword in keywords):
            return col

    # Check for datetime dtype
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    return None

def main():
    parser = argparse.ArgumentParser(description="Align low-frequency lab data with high-frequency real-time data for soft sensing.")
    parser.add_argument("lab_data", help="Path to the low-frequency lab data Excel file.")
    parser.add_argument("rt_data", help="Path to the high-frequency real-time data Excel file.")
    parser.add_argument("-o", "--output", help="Path for the output aligned Excel file.", required=True)

    args = parser.parse_args()

    try:
        lab_df = pd.read_excel(args.lab_data)
        rt_df = pd.read_excel(args.rt_data)
    except Exception as e:
        print(f"Error reading input files: {e}", file=sys.stderr)
        sys.exit(1)

    lab_time_col = find_time_column(lab_df)

    if not lab_time_col:
        print(f"Error: Could not automatically detect timestamp column in lab data.", file=sys.stderr)
        sys.exit(1)

    rt_time_col = find_time_column(rt_df)

    if not rt_time_col:
        print(f"Error: Could not automatically detect timestamp column in real-time data.", file=sys.stderr)
        sys.exit(1)

    print(f"Detected time columns: '{lab_time_col}' in lab data, '{rt_time_col}' in real-time data.")

    # Standardize time column names to ease merging
    lab_df = lab_df.rename(columns={lab_time_col: 'timestamp'})
    rt_df = rt_df.rename(columns={rt_time_col: 'timestamp'})

    # Ensure they are datetime
    try:
        lab_df['timestamp'] = pd.to_datetime(lab_df['timestamp'])
        rt_df['timestamp'] = pd.to_datetime(rt_df['timestamp'])
    except Exception as e:
        print(f"Error converting timestamp columns to datetime: {e}", file=sys.stderr)
        sys.exit(1)

    # Sort by timestamp for merge_asof
    lab_df = lab_df.sort_values('timestamp').reset_index(drop=True)
    rt_df = rt_df.sort_values('timestamp').reset_index(drop=True)

    # Align data using merge_asof
    # For each row in lab_data, find the closest preceding row in rt_data
    try:
        aligned_df = pd.merge_asof(lab_df, rt_df, on='timestamp', direction='backward')
    except Exception as e:
        print(f"Error aligning data: {e}", file=sys.stderr)
        sys.exit(1)

    # Save output
    try:
        aligned_df.to_excel(args.output, index=False)
        print(f"Aligned data successfully saved to {args.output}")
    except Exception as e:
        print(f"Error saving output file: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
