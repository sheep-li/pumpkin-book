import argparse
import pandas as pd
from soft_sensing.data_processor import align_data

def main():
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data for soft sensing.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data Excel file")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file")
    parser.add_argument("-o", "--output", dest="output_file", required=True, help="Path for the merged output Excel file")
    parser.add_argument("-t", "--target", dest="target_col", help="Target column (optional, not used in alignment directly but specified in memory)")

    args = parser.parse_args()

    # Read the data
    try:
        lab_data_df = pd.read_excel(args.lab_data_file)
        rt_data_df = pd.read_excel(args.rt_data_file)
    except Exception as e:
        print(f"Error reading Excel files: {e}")
        return

    # Align the data
    try:
        merged_df = align_data(lab_data_df, rt_data_df)
    except Exception as e:
        print(f"Error aligning data: {e}")
        return

    # Write the output
    try:
        merged_df.to_excel(args.output_file, index=False)
        print(f"Merged data successfully saved to {args.output_file}")
    except Exception as e:
        print(f"Error saving merged data to Excel: {e}")

if __name__ == "__main__":
    main()
