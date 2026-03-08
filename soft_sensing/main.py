import argparse
import pandas as pd
import sys

def find_datetime_column(df):
    """Find the first datetime column in the dataframe."""
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Try to parse string columns to datetime
    for col in df.columns:
        try:
            parsed = pd.to_datetime(df[col], format='mixed')
            # Check if it actually looks like datetime (not just numbers converted)
            if pd.api.types.is_datetime64_any_dtype(parsed):
                df[col] = parsed
                return col
        except:
            pass
    return None

def align_data(lab_file, rt_file, target_col, output_file):
    print(f"Reading lab data from {lab_file}...")
    try:
        df_lab = pd.read_excel(lab_file)
    except Exception as e:
        print(f"Error reading {lab_file}: {e}")
        sys.exit(1)

    print(f"Reading real-time data from {rt_file}...")
    try:
        df_rt = pd.read_excel(rt_file)
    except Exception as e:
        print(f"Error reading {rt_file}: {e}")
        sys.exit(1)

    lab_time_col = find_datetime_column(df_lab)
    rt_time_col = find_datetime_column(df_rt)

    if not lab_time_col:
        print("Error: Could not find a datetime column in the lab data.")
        sys.exit(1)
    if not rt_time_col:
        print("Error: Could not find a datetime column in the real-time data.")
        sys.exit(1)

    print(f"Detected time column in lab data: '{lab_time_col}'")
    print(f"Detected time column in real-time data: '{rt_time_col}'")

    # Check if target_col exists in either dataframe
    if target_col and target_col not in df_lab.columns and target_col not in df_rt.columns:
        print(f"Warning: target column '{target_col}' not found in either dataset.")

    # Rename time columns to a common name for merging
    df_lab = df_lab.rename(columns={lab_time_col: 'timestamp'})
    df_rt = df_rt.rename(columns={rt_time_col: 'timestamp'})

    # Drop overlapping non-timestamp columns (except target if overlapping)
    common_cols = set(df_lab.columns).intersection(set(df_rt.columns)) - {'timestamp'}
    if common_cols:
        print(f"Handling overlapping columns: {common_cols}")
        # Keep overlapping columns from lab data, add suffix to rt data
        df_rt = df_rt.rename(columns={col: f"{col}_rt" for col in common_cols})

    # Merge on timestamp with inner join to get common timestamps
    print("Aligning data on common timestamps...")
    df_merged = pd.merge(df_lab, df_rt, on='timestamp', how='inner')

    print(f"Merged data has {len(df_merged)} rows.")

    print(f"Saving merged data to {output_file}...")
    try:
        df_merged.to_excel(output_file, index=False)
        print("Done.")
    except Exception as e:
        print(f"Error saving to {output_file}: {e}")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Align laboratory data and real-time data by common timestamps for soft sensing tasks.")
    parser.add_argument("lab_data", help="Path to the laboratory data Excel file (.xlsx)")
    parser.add_argument("rt_data", help="Path to the real-time data Excel file (.xlsx)")
    parser.add_argument("target_col", nargs='?', help="Target column for the soft sensing task", default=None)
    parser.add_argument("-o", "--output", help="Path to the output Excel file", default="aligned_data.xlsx")

    args = parser.parse_args()

    align_data(args.lab_data, args.rt_data, args.target_col, args.output)

if __name__ == "__main__":
    main()
