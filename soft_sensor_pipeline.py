import argparse
import pandas as pd
import numpy as np

def detect_time_column(df):
    """
    Detects the time column in a DataFrame by checking common headers or
    parsing the first 10 rows of non-numeric columns.
    """
    common_time_names = ['time', 'date', 'timestamp', 'datetime', 't']

    # 1. Check for exact or common name match (case insensitive)
    for col in df.columns:
        if str(col).lower() in common_time_names:
            return col

    # 2. Try to parse non-numeric columns
    non_numeric_cols = df.select_dtypes(exclude=[np.number]).columns
    for col in non_numeric_cols:
        try:
            # Check the first 10 rows
            pd.to_datetime(df[col].head(10))
            return col
        except:
            continue

    raise ValueError("Could not automatically detect a time column. Please specify it manually if needed.")

def main():
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data for soft sensing tasks.")
    parser.add_argument('lab_data', help="Path to the laboratory data .xlsx file")
    parser.add_argument('rt_data', help="Path to the real-time data .xlsx file")
    parser.add_argument('-o', '--output', required=True, help="Path for the aligned output .xlsx file")

    args = parser.parse_args()

    print(f"Loading laboratory data from {args.lab_data}...")
    lab_df = pd.read_excel(args.lab_data)

    print(f"Loading real-time data from {args.rt_data}...")
    rt_df = pd.read_excel(args.rt_data)

    # Detect time columns
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    print(f"Detected laboratory time column: '{lab_time_col}'")
    print(f"Detected real-time time column: '{rt_time_col}'")

    # Convert time columns to datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort DataFrames by time columns
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Align data using merge_asof
    # Laboratory data is on the left because it contains sparse target measurements
    # We want to match the most recent real-time data to each laboratory measurement
    print("Aligning data...")
    aligned_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    # Filter unmatched rows
    # Drop rows where real-time time column is missing after merge (no match found)
    aligned_df = aligned_df.dropna(subset=[rt_time_col]).reset_index(drop=True)

    print(f"Saving aligned data to {args.output}...")
    aligned_df.to_excel(args.output, index=False)
    print("Done!")

if __name__ == "__main__":
    main()
