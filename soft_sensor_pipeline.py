import argparse
import pandas as pd
import numpy as np

def detect_time_column(df):
    """
    Detect time column by checking common headers or parsing non-numeric columns.
    """
    common_names = ['time', 'date', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # Try parsing first 10 rows
    for col in df.select_dtypes(exclude=[np.number]).columns:
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except Exception:
            continue

    raise ValueError("Could not detect a time column.")

def main():
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing.")
    parser.add_argument("lab_data", help="Path to the laboratory data .xlsx file")
    parser.add_argument("rt_data", help="Path to the real-time data .xlsx file")
    parser.add_argument("-o", "--output", default="aligned_data.xlsx", help="Path to the output .xlsx file")
    args = parser.parse_args()

    # Load data
    print("Loading data...")
    lab_df = pd.read_excel(args.lab_data)
    rt_df = pd.read_excel(args.rt_data)

    # Detect time columns
    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    print(f"Detected laboratory time column: '{lab_time_col}'")
    print(f"Detected real-time time column: '{rt_time_col}'")

    # Drop NaNs in time columns
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Convert to datetime to ensure correct sorting and merging
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort dataframes by time column (required for merge_asof)
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Perform alignment
    print("Aligning data...")
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    # Selectively remove rows without matches
    rt_cols_to_check = [col for col in rt_df.columns if col != rt_time_col]
    merged_df = merged_df.dropna(subset=rt_cols_to_check, how='all').reset_index(drop=True)

    # Export to output file
    print(f"Exporting to {args.output}...")
    merged_df.to_excel(args.output, index=False)
    print("Done!")

if __name__ == "__main__":
    main()
