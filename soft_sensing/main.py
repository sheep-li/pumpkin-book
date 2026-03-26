import pandas as pd
import argparse
import sys

def detect_time_column(df):
    """Automatically detect the time column based on type or common headers."""
    # Check for datetime types
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check for common headers
    common_headers = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_headers:
            return col

    return None

def align_data(lab_file, rt_file, output_file, target_col=None):
    try:
        lab_df = pd.read_excel(lab_file)
        rt_df = pd.read_excel(rt_file)
    except Exception as e:
        print(f"Error reading Excel files: {e}")
        sys.exit(1)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    if not lab_time_col:
        print(f"Could not detect time column in laboratory data file: {lab_file}")
        sys.exit(1)
    if not rt_time_col:
        print(f"Could not detect time column in real-time data file: {rt_file}")
        sys.exit(1)

    # Convert to datetime if they are not already
    try:
        lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
        rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])
    except Exception as e:
        print(f"Error converting time columns to datetime: {e}")
        sys.exit(1)

    # Sort by time columns before merge_asof
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # In soft sensing data alignment, laboratory data is used as the base
    # (left dataframe in pandas.merge_asof) because it contains sparse target
    # measurements, while the more frequent real-time data (right dataframe) is matched to it.

    # Align the data
    try:
        aligned_df = pd.merge_asof(
            lab_df,
            rt_df,
            left_on=lab_time_col,
            right_on=rt_time_col,
            direction='nearest'
        )
    except Exception as e:
        print(f"Error aligning data: {e}")
        sys.exit(1)

    # Output to excel
    try:
        if target_col:
            # According to memory, when target_col is provided, output multi-sheet.
            # We will just write Aligned_Data here as per user's alignment request.
            with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
                aligned_df.to_excel(writer, sheet_name='Aligned_Data', index=False)
        else:
            aligned_df.to_excel(output_file, index=False)

        print(f"Successfully aligned data and saved to {output_file}")
    except Exception as e:
        print(f"Error saving output file: {e}")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data for soft sensing.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data Excel file (.xlsx)")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file (.xlsx)")
    parser.add_argument("target_col", nargs='?', default=None, help="Target column (optional)")
    parser.add_argument("-o", "--output", dest="output_file", required=True, help="Path to the output Excel file (.xlsx)")

    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.output_file, args.target_col)

if __name__ == "__main__":
    main()
