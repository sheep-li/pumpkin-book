import pandas as pd
import argparse
import sys
import warnings

warnings.filterwarnings('ignore', category=UserWarning, module='openpyxl')

def detect_timestamp_column(df):
    keywords = ['time', 'timestamp', 'date', 'datetime', '时间']
    # Check by keywords first
    for col in df.columns:
        if any(keyword in str(col).lower() for keyword in keywords):
            return col

    # Check by datetime dtype
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Try converting columns to datetime, see if it works
    for col in df.columns:
        if df[col].dtype == 'object' or df[col].dtype == 'string':
            try:
                # Test the first non-null value
                first_valid = df[col].dropna().iloc[0]
                pd.to_datetime(first_valid)
                return col
            except:
                pass

    return None

def main():
    parser = argparse.ArgumentParser(description="Align lab data with real-time data for soft sensing tasks.")
    parser.add_argument("lab_data_file", help="Path to the lab data Excel file")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file")
    parser.add_argument("-o", "--output_file", default="aligned_data.xlsx", help="Path to the output aligned Excel file")

    args = parser.parse_args()

    try:
        lab_df = pd.read_excel(args.lab_data_file)
        rt_df = pd.read_excel(args.rt_data_file)
    except Exception as e:
        print(f"Error reading Excel files: {e}")
        sys.exit(1)

    lab_time_col = detect_timestamp_column(lab_df)
    rt_time_col = detect_timestamp_column(rt_df)

    if not lab_time_col:
        print("Could not detect timestamp column in lab data.")
        sys.exit(1)
    if not rt_time_col:
        print("Could not detect timestamp column in real-time data.")
        sys.exit(1)

    print(f"Detected lab data timestamp column: {lab_time_col}")
    print(f"Detected real-time data timestamp column: {rt_time_col}")

    # Convert to datetime
    try:
        lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
        rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])
    except Exception as e:
        print(f"Error converting timestamp columns to datetime: {e}")
        sys.exit(1)

    # Sort by timestamp
    lab_df = lab_df.sort_values(by=lab_time_col).reset_index(drop=True)
    rt_df = rt_df.sort_values(by=rt_time_col).reset_index(drop=True)

    # Remove rows with NaT in timestamp
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Rename timestamp columns to a common name to perform merge_asof
    common_time_col = 'timestamp'
    if lab_time_col != common_time_col:
        lab_df = lab_df.rename(columns={lab_time_col: common_time_col})
    if rt_time_col != common_time_col:
        rt_df = rt_df.rename(columns={rt_time_col: common_time_col})

    # Ensure there are no duplicate columns before merging
    lab_cols = set(lab_df.columns) - {common_time_col}
    rt_cols = set(rt_df.columns) - {common_time_col}
    overlap = lab_cols.intersection(rt_cols)
    if overlap:
        rt_df = rt_df.rename(columns={col: f"{col}_rt" for col in overlap})

    # We want to match real-time data to the closest preceding lab data timestamp
    # or match lab data to closest preceding real-time data?
    # Usually in soft sensing we predict lab data (low freq) using real-time data (high freq).
    # So for every lab data point, we find the closest preceding real-time data.
    try:
        aligned_df = pd.merge_asof(lab_df, rt_df, on=common_time_col, direction='backward')
    except Exception as e:
        print(f"Error during alignment: {e}")
        sys.exit(1)

    try:
        aligned_df.to_excel(args.output_file, index=False)
        print(f"Successfully aligned data. Output saved to: {args.output_file}")
    except Exception as e:
        print(f"Error saving output file: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
