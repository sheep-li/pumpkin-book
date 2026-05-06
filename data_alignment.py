import argparse
import pandas as pd
import numpy as np

def detect_time_column(df):
    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    # Check headers directly
    for col in df.columns:
        if str(col).lower().strip() in common_names:
            return col

    # Try parsing first 10 rows
    for col in df.select_dtypes(exclude=[np.number]).columns:
        try:
            pd.to_datetime(df[col].head(10))
            return col
        except (ValueError, TypeError):
            continue

    raise ValueError("Could not automatically detect the time column. Please ensure it contains standard date/time strings or is named appropriately.")

def align_data(lab_file, rt_file, output_file):
    # Read files
    df_lab = pd.read_excel(lab_file)
    df_rt = pd.read_excel(rt_file)

    # Detect time columns
    lab_time_col = detect_time_column(df_lab)
    rt_time_col = detect_time_column(df_rt)

    print(f"Detected laboratory time column: {lab_time_col}")
    print(f"Detected real-time time column: {rt_time_col}")

    # Ensure they are datetime
    df_lab[lab_time_col] = pd.to_datetime(df_lab[lab_time_col])
    df_rt[rt_time_col] = pd.to_datetime(df_rt[rt_time_col])

    # Drop rows where time column is NaN and sort
    df_lab = df_lab.dropna(subset=[lab_time_col]).sort_values(by=lab_time_col)
    df_rt = df_rt.dropna(subset=[rt_time_col]).sort_values(by=rt_time_col)

    # Perform backward merge
    df_aligned = pd.merge_asof(
        left=df_lab,
        right=df_rt,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Determine real-time columns that were added
    # The columns that came from the right df (df_rt) will have '_rt' suffix if they overlap,
    # or just their original name if they don't overlap with df_lab (except the right_on column, which is dropped or not added directly unless there's no conflict)
    # Actually, merge_asof drops right_on if it overlaps with left_on, but if they have different names, both are kept.
    rt_cols_to_check = []
    for col in df_rt.columns:
        if col == rt_time_col:
            # rt time column might be in the merged df if its name was different from lab_time_col
            if col in df_aligned.columns and col != lab_time_col:
                 rt_cols_to_check.append(col)
        else:
            if col in df_lab.columns:
                rt_cols_to_check.append(col + '_rt')
            else:
                rt_cols_to_check.append(col)

    # Selectively drop rows where no match was found in rt data
    if rt_cols_to_check:
        df_aligned = df_aligned.dropna(subset=rt_cols_to_check, how='all').reset_index(drop=True)

    # Save to output file
    df_aligned.to_excel(output_file, index=False)
    print(f"Aligned data saved to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data for soft sensing tasks.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data .xlsx file")
    parser.add_argument("rt_data_file", help="Path to the real-time data .xlsx file")
    parser.add_argument("-o", "--output", dest="output_file", required=True, help="Path for the aligned output .xlsx file")

    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.output_file)
