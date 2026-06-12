import argparse
import pandas as pd
import numpy as np

def align_data(lab_file, rt_file, output_file):
    """
    Aligns laboratory data with real-time data using pandas.merge_asof.
    Lab data is used as the base because it contains sparse target measurements.
    """
    print(f"Loading laboratory data from {lab_file}...")
    lab_df = pd.read_excel(lab_file)

    print(f"Loading real-time data from {rt_file}...")
    rt_df = pd.read_excel(rt_file)

    def find_time_col(df):
        # Check common names
        for col in df.columns:
            col_lower = str(col).lower()
            if any(name in col_lower for name in ['time', 'date', 'timestamp', '时间', '日期']):
                return col
        # Check datetime dtype
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                return col
        # Try parsing
        for col in df.columns:
            if df[col].dtype != 'object':
                continue
            try:
                pd.to_datetime(df[col].head(10))
                return col
            except:
                pass
        raise ValueError("Could not automatically detect the time column.")

    lab_time_col = find_time_col(lab_df)
    rt_time_col = find_time_col(rt_df)

    print(f"Detected laboratory time column: '{lab_time_col}'")
    print(f"Detected real-time time column: '{rt_time_col}'")

    # Convert to datetime and sort
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Drop missing timestamps
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort
    lab_df = lab_df.sort_values(lab_time_col)
    rt_df = rt_df.sort_values(rt_time_col)

    print("Aligning data using pandas.merge_asof (direction='backward')...")
    # Perform alignment
    # Direction='backward' means for each lab timestamp, we find the closest *previous* or *exact* real-time timestamp
    aligned_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Optional: Fill missing values after merge with forward and backward fill (as specified in memory)
    # Using specific reassignment to avoid deprecated inplace
    aligned_df = aligned_df.ffill().bfill()

    print(f"Saving aligned data to {output_file}...")
    aligned_df.to_excel(output_file, index=False)
    print("Alignment completed successfully.")

def main():
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing tasks.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data .xlsx file")
    parser.add_argument("rt_data_file", help="Path to the real-time data .xlsx file")
    parser.add_argument("-o", "--output", dest="output_file", default="aligned_data.xlsx", help="Path to save the aligned data .xlsx file")

    args = parser.parse_args()

    try:
        align_data(args.lab_data_file, args.rt_data_file, args.output_file)
    except Exception as e:
        print(f"Error during alignment: {e}")

if __name__ == "__main__":
    main()
