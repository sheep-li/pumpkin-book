import argparse
import pandas as pd
import numpy as np

def find_time_column(df):
    """
    Finds the likely time column in a DataFrame.
    Checks headers for common time-related keywords.
    If none found, attempts to parse the first few rows as dates (excluding numeric types).
    """
    time_keywords = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in time_keywords:
            return col

    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except:
            pass

    raise ValueError("Could not automatically detect the time column. Please ensure one column contains time data.")

def align_data(lab_file, rt_file, output_file):
    # Load the datasets
    try:
        lab_df = pd.read_excel(lab_file)
    except Exception as e:
        print(f"Error reading {lab_file}: {e}")
        return

    try:
        rt_df = pd.read_excel(rt_file)
    except Exception as e:
        print(f"Error reading {rt_file}: {e}")
        return

    # Find time columns
    try:
        lab_time_col = find_time_column(lab_df)
        rt_time_col = find_time_column(rt_df)
    except ValueError as e:
        print(e)
        return

    print(f"Detected laboratory time column: '{lab_time_col}'")
    print(f"Detected real-time time column: '{rt_time_col}'")

    # Drop missing values in time columns
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Convert to datetime
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Sort dataframes by time column (required for merge_asof)
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Use merge_asof
    # laboratory data is left (base), real-time is right
    try:
        merged_df = pd.merge_asof(
            lab_df,
            rt_df,
            left_on=lab_time_col,
            right_on=rt_time_col,
            direction='backward',
            suffixes=('', '_rt')
        )
    except Exception as e:
        print(f"Error during merge_asof: {e}")
        return

    # Drop unmatched rows (where real-time variables are mostly NaN)
    # Be careful, if lab and rt had the same time col name, it's unified without suffix.
    rt_cols_to_check = [col for col in rt_df.columns if col != rt_time_col]
    # We need to use the suffixed names if there was a collision
    merged_rt_cols = []
    for col in rt_cols_to_check:
        if col in lab_df.columns and col != lab_time_col:
            merged_rt_cols.append(col + '_rt')
        else:
            merged_rt_cols.append(col)

    if merged_rt_cols:
        merged_df = merged_df.dropna(subset=merged_rt_cols, how='all')

    # Save to Excel
    try:
        merged_df.to_excel(output_file, index=False)
        print(f"Successfully aligned data and saved to {output_file}")
    except Exception as e:
        print(f"Error saving output file: {e}")


def main():
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data Excel file (.xlsx)")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file (.xlsx)")
    parser.add_argument("-o", "--output_file", required=True, help="Path for the output aligned Excel file (.xlsx)")

    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.output_file)

if __name__ == "__main__":
    main()
