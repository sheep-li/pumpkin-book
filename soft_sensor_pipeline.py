import pandas as pd
import argparse
import sys

def find_time_column(df):
    """Automatically detect the time column in a dataframe."""
    common_names = ['time', 'date', 'timestamp', 'datetime', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # If not found by name, try to parse the first 10 rows
    for col in df.columns:
        # Skip purely numeric columns that shouldn't be parsed as dates
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except Exception:
            pass
    return None

def align_data(lab_file, rt_file, output_file):
    print(f"Loading laboratory data from {lab_file}...")
    df_lab = pd.read_excel(lab_file)
    print(f"Loading real-time data from {rt_file}...")
    df_rt = pd.read_excel(rt_file)

    time_col_lab = find_time_column(df_lab)
    if not time_col_lab:
        print("Error: Could not automatically detect the time column in the laboratory data.")
        sys.exit(1)

    time_col_rt = find_time_column(df_rt)
    if not time_col_rt:
        print("Error: Could not automatically detect the time column in the real-time data.")
        sys.exit(1)

    print(f"Detected time column in laboratory data: '{time_col_lab}'")
    print(f"Detected time column in real-time data: '{time_col_rt}'")

    # Convert to datetime, dropping invalid
    df_lab[time_col_lab] = pd.to_datetime(df_lab[time_col_lab], errors='coerce')
    df_rt[time_col_rt] = pd.to_datetime(df_rt[time_col_rt], errors='coerce')

    # Drop missing times and sort
    df_lab = df_lab.dropna(subset=[time_col_lab]).sort_values(by=time_col_lab)
    df_rt = df_rt.dropna(subset=[time_col_rt]).sort_values(by=time_col_rt)

    print("Aligning data using backward direction...")
    # Perform merge_asof
    # Lab data is left (base), real-time data is right
    merged_df = pd.merge_asof(
        df_lab,
        df_rt,
        left_on=time_col_lab,
        right_on=time_col_rt,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Identify real-time columns
    rt_cols_to_check = []
    for col in df_rt.columns:
        if col == time_col_rt:
            continue
        if col in df_lab.columns:
            rt_cols_to_check.append(f"{col}_rt")
        else:
            rt_cols_to_check.append(col)

    # Keep only the columns that actually exist in the merged dataframe to avoid KeyError
    rt_cols_to_check = [col for col in rt_cols_to_check if col in merged_df.columns]

    # Drop rows where no real-time match was found (all real-time cols are NaN)
    if rt_cols_to_check:
        merged_df = merged_df.dropna(subset=rt_cols_to_check, how='all').reset_index(drop=True)
    else:
        merged_df = merged_df.reset_index(drop=True)

    print(f"Saving aligned data to {output_file}...")
    merged_df.to_excel(output_file, index=False)
    print("Data alignment complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing tasks.")
    parser.add_argument("lab_data", help="Path to the laboratory data .xlsx file")
    parser.add_argument("rt_data", help="Path to the real-time data .xlsx file")
    parser.add_argument("-o", "--output", default="aligned_output.xlsx", help="Path to the output .xlsx file")

    args = parser.parse_args()

    align_data(args.lab_data, args.rt_data, args.output)
