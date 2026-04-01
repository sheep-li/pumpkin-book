import argparse
import sys
import pandas as pd
from soft_sensing.data_processor import align_data

def main():
    parser = argparse.ArgumentParser(description="Soft sensing data alignment tool for laboratory and real-time data.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data Excel file (.xlsx)")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file (.xlsx)")
    parser.add_argument("-o", "--output", dest="output_file", required=True, help="Path for the output aligned Excel file (.xlsx)")

    args = parser.parse_args()

    try:
        print(f"Loading laboratory data from {args.lab_data_file}...")
        lab_df = pd.read_excel(args.lab_data_file)

        print(f"Loading real-time data from {args.rt_data_file}...")
        rt_df = pd.read_excel(args.rt_data_file)

        print("Aligning data using nearest timestamps...")
        aligned_df = align_data(lab_df, rt_df)

        print(f"Saving aligned data to {args.output_file}...")
        aligned_df.to_excel(args.output_file, index=False)

        print("Done!")
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
