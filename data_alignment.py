import argparse
import pandas as pd

def detect_time_column(df):
    common_headers = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in common_headers:
            return col

    # Exclude numeric types
    potential_cols = df.select_dtypes(exclude=['number']).columns
    for col in potential_cols:
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except Exception:
            continue
    return None

def align_data(lab_file, rt_file, output_file):
    print(f"Reading {lab_file}...")
    lab_df = pd.read_excel(lab_file)
    print(f"Reading {rt_file}...")
    rt_df = pd.read_excel(rt_file)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    if not lab_time_col:
        raise ValueError("Could not detect time column in lab data.")
    if not rt_time_col:
        raise ValueError("Could not detect time column in real-time data.")

    print(f"Lab time column: '{lab_time_col}'")
    print(f"Real-time time column: '{rt_time_col}'")

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Drop rows with NaT in time columns (common in messy Excel files)
    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Perform merge_asof
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Dynamically drop unmatched rows based on real-time columns
    rt_cols_to_check = [col for col in merged_df.columns if col not in lab_df.columns]

    if len(rt_cols_to_check) > 0:
        merged_df = merged_df.dropna(subset=rt_cols_to_check, how='all')

    merged_df.to_excel(output_file, index=False)
    print(f"Successfully aligned data and saved to {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing tasks.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data .xlsx file")
    parser.add_argument("rt_data_file", help="Path to the real-time data .xlsx file")
    parser.add_argument("-o", "--output_file", dest="output_file", default="aligned_output.xlsx", help="Path to save the output .xlsx file")

    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.output_file)
