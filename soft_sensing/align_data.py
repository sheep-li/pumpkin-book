import pandas as pd
import argparse
import os

def detect_time_column(df):
    """
    Automatically detect the timestamp column by checking for keywords or datetime data types.
    """
    keywords = ['time', 'timestamp', 'date', 'datetime', '时间']

    # Check column names
    for col in df.columns:
        if any(keyword in str(col).lower() for keyword in keywords):
            return col

    # Check data types
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    return None

def align_data(lab_file, rt_file, output_file):
    print(f"Loading lab data from {lab_file}...")
    try:
        df_lab = pd.read_excel(lab_file)
    except Exception as e:
        print(f"Error reading lab data: {e}")
        return

    print(f"Loading real-time data from {rt_file}...")
    try:
        df_rt = pd.read_excel(rt_file)
    except Exception as e:
        print(f"Error reading real-time data: {e}")
        return

    # Detect time columns
    time_col_lab = detect_time_column(df_lab)
    time_col_rt = detect_time_column(df_rt)

    if not time_col_lab:
        print("Could not automatically detect the time column in the lab data file.")
        return
    if not time_col_rt:
        print("Could not automatically detect the time column in the real-time data file.")
        return

    print(f"Detected lab time column: '{time_col_lab}'")
    print(f"Detected real-time time column: '{time_col_rt}'")

    # Convert to datetime
    df_lab[time_col_lab] = pd.to_datetime(df_lab[time_col_lab])
    df_rt[time_col_rt] = pd.to_datetime(df_rt[time_col_rt])

    # Sort by time
    df_lab = df_lab.sort_values(by=time_col_lab).reset_index(drop=True)
    df_rt = df_rt.sort_values(by=time_col_rt).reset_index(drop=True)

    # Standardize time column name for merging
    # Let's rename both to 'timestamp'
    df_lab = df_lab.rename(columns={time_col_lab: 'timestamp'})
    df_rt = df_rt.rename(columns={time_col_rt: 'timestamp'})

    print("Aligning data using merge_asof...")
    # Merge asof, backward direction means for each lab data timestamp,
    # it looks for the closest preceding real-time data timestamp.
    df_aligned = pd.merge_asof(
        df_lab,
        df_rt,
        on='timestamp',
        direction='backward'
    )

    print(f"Saving aligned data to {output_file}...")
    try:
        df_aligned.to_excel(output_file, index=False)
        print("Alignment complete.")
    except Exception as e:
        print(f"Error saving aligned data: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align low-frequency lab data with high-frequency real-time data.")
    parser.add_argument("lab_data", help="Path to the lab data .xlsx file")
    parser.add_argument("real_time_data", help="Path to the real-time data .xlsx file")
    parser.add_argument("-o", "--output", help="Path to the output .xlsx file", default="aligned_data.xlsx")

    args = parser.parse_args()

    if not os.path.exists(args.lab_data):
        print(f"Error: Lab data file '{args.lab_data}' does not exist.")
        exit(1)

    if not os.path.exists(args.real_time_data):
        print(f"Error: Real-time data file '{args.real_time_data}' does not exist.")
        exit(1)

    align_data(args.lab_data, args.real_time_data, args.output)
