import argparse
import pandas as pd
import sys

def align_data(lab_path, rt_path, target_col=None, output_path='aligned_data.xlsx'):
    try:
        lab_df = pd.read_excel(lab_path)
        rt_df = pd.read_excel(rt_path)

        # Assume the first column is the timestamp if not otherwise specified
        lab_time_col = lab_df.columns[0]
        rt_time_col = rt_df.columns[0]

        lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
        rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

        merged_df = pd.merge(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, how='inner')

        merged_df.to_excel(output_path, index=False)
        print(f"Successfully aligned {len(merged_df)} rows. Saved to {output_path}")
    except Exception as e:
        print(f"Error aligning data: {e}")
        sys.exit(1)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Align lab data and real-time data based on timestamps.')
    parser.add_argument('lab_data_file', help='Path to lab data Excel file')
    parser.add_argument('rt_data_file', help='Path to real-time data Excel file')
    parser.add_argument('target_col', nargs='?', default=None, help='Target column (optional)')
    parser.add_argument('-o', '--output_file', default='aligned_data.xlsx', help='Output file path')

    args = parser.parse_args()
    align_data(args.lab_data_file, args.rt_data_file, args.target_col, args.output_file)
