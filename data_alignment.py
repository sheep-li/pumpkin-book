import argparse
import pandas as pd
import sys

def detect_time_column(df):
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if str(col).lower() in common_names:
            return col

    # Parse first 10 rows to detect time column
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except:
            continue

    return None

def main():
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing.")
    parser.add_argument("lab_data", help="Path to laboratory data Excel file")
    parser.add_argument("rt_data", help="Path to real-time data Excel file")
    parser.add_argument("-o", "--output", required=True, help="Path for output Excel file")
    args = parser.parse_args()

    try:
        lab_df = pd.read_excel(args.lab_data)
        rt_df = pd.read_excel(args.rt_data)
    except Exception as e:
        print(f"Error reading Excel files: {e}")
        sys.exit(1)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    if not lab_time_col:
        print("Could not detect time column in laboratory data.")
        sys.exit(1)
    if not rt_time_col:
        print("Could not detect time column in real-time data.")
        sys.exit(1)

    print(f"Detected lab time column: {lab_time_col}")
    print(f"Detected real-time time column: {rt_time_col}")

    # Convert to datetime to ensure proper sorting and merging
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    # Drop NaNs in time columns and sort both dataframes
    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(by=lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(by=rt_time_col)

    # Perform merge_asof
    # laboratory data is left (base), real-time data is right
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Drop rows where no real-time data was matched
    # rt_cols_to_check must account for suffixes added to overlapping columns
    overlap_cols = set(lab_df.columns).intersection(set(rt_df.columns))

    rt_cols_to_check = []
    for col in rt_df.columns:
        if col == rt_time_col:
            if lab_time_col != rt_time_col:
                # if time column names are different, the rt time col is kept as is in the merged dataframe
                rt_cols_to_check.append(col)
            # if they are the same, the column is merged and there is no separate rt time column
            continue

        if col in overlap_cols:
             rt_cols_to_check.append(f"{col}_rt")
        else:
             rt_cols_to_check.append(col)

    if rt_cols_to_check:
        merged_df = merged_df.dropna(subset=rt_cols_to_check, how='all').reset_index(drop=True)

    try:
        merged_df.to_excel(args.output, index=False)
        print(f"Successfully aligned data and saved to {args.output}")
    except Exception as e:
        print(f"Error saving output file: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
