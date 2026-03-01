import pandas as pd
import argparse

def find_timestamp_column(df):
    keywords = ['time', 'timestamp', 'date', 'datetime', '时间']
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
    for col in df.columns:
        if any(keyword in str(col).lower() for keyword in keywords):
            return col
    return None

def main():
    parser = argparse.ArgumentParser(description="Align lab data and real-time data for soft sensing.")
    parser.add_argument('lab_data_file', help="Path to the lab data Excel file")
    parser.add_argument('rt_data_file', help="Path to the real-time data Excel file")
    parser.add_argument('-o', '--output', required=True, help="Path to the output Excel file")

    args = parser.parse_args()

    lab_df = pd.read_excel(args.lab_data_file)
    rt_df = pd.read_excel(args.rt_data_file)

    lab_time_col = find_timestamp_column(lab_df)
    rt_time_col = find_timestamp_column(rt_df)

    if not lab_time_col:
        raise ValueError("Could not automatically detect timestamp column in lab data.")
    if not rt_time_col:
        raise ValueError("Could not automatically detect timestamp column in real-time data.")

    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    if rt_time_col != lab_time_col:
        rt_df = rt_df.rename(columns={rt_time_col: lab_time_col})

    time_col = lab_time_col

    lab_df = lab_df.sort_values(by=time_col).reset_index(drop=True)
    rt_df = rt_df.sort_values(by=time_col).reset_index(drop=True)

    # According to memory: uses pandas.merge_asof with direction='backward' to match real-time data to the closest preceding lab data timestamp.
    # If the user wants to align real-time features to lab targets (standard for training):
    merged_df = pd.merge_asof(lab_df, rt_df, on=time_col, direction='backward')

    merged_df.to_excel(args.output, index=False)
    print(f"Successfully aligned data and saved to {args.output}")

if __name__ == '__main__':
    main()
