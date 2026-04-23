import argparse
import pandas as pd

def detect_time_column(df):
    # Exclude numeric columns
    non_numeric_cols = df.select_dtypes(exclude=['number']).columns
    for col in non_numeric_cols:
        try:
            # Attempt to parse the first 10 rows using pd.to_datetime
            pd.to_datetime(df[col].head(10))
            return col
        except Exception:
            continue
    raise ValueError("Could not automatically detect a time column in the dataframe.")

def align_data(lab_file, rt_file, output_file):
    print(f"Reading lab data from {lab_file}...")
    df_lab = pd.read_excel(lab_file)

    print(f"Reading real-time data from {rt_file}...")
    df_rt = pd.read_excel(rt_file)

    lab_time_col = detect_time_column(df_lab)
    rt_time_col = detect_time_column(df_rt)

    print(f"Detected time column in lab data: '{lab_time_col}'")
    print(f"Detected time column in real-time data: '{rt_time_col}'")

    # Ensure time columns are parsed as datetime
    df_lab[lab_time_col] = pd.to_datetime(df_lab[lab_time_col])
    df_rt[rt_time_col] = pd.to_datetime(df_rt[rt_time_col])

    # Sort dataframes by their time columns
    df_lab = df_lab.sort_values(by=lab_time_col).reset_index(drop=True)
    df_rt = df_rt.sort_values(by=rt_time_col).reset_index(drop=True)

    print("Aligning data...")
    # Align data using merge_asof
    merged_df = pd.merge_asof(
        df_lab,
        df_rt,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    # Drop rows where the real-time time column is NaN (meaning no match was found)
    merged_df = merged_df.dropna(subset=[rt_time_col]).reset_index(drop=True)

    print(f"Saving aligned data to {output_file}...")
    merged_df.to_excel(output_file, index=False)
    print("Alignment completed successfully!")

def main():
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data for soft sensing.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data .xlsx file")
    parser.add_argument("rt_data_file", help="Path to the real-time data .xlsx file")
    parser.add_argument("-o", "--output", required=True, help="Path for the output .xlsx file")

    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.output)

if __name__ == "__main__":
    main()
