import argparse
import pandas as pd
import sys
import os

# Add parent directory to sys.path to allow execution directly or as module
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from soft_sensing.data_processor import align_data

def main():
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data based on timestamps.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data Excel file (.xlsx).")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file (.xlsx).")
    parser.add_argument("-o", "--output", required=True, help="Path for the output aligned data Excel file (.xlsx).")

    args = parser.parse_args()

    try:
        print(f"Reading lab data from {args.lab_data_file}...")
        lab_df = pd.read_excel(args.lab_data_file)
        print(f"Reading real-time data from {args.rt_data_file}...")
        rt_df = pd.read_excel(args.rt_data_file)

        print("Aligning data...")
        aligned_df = align_data(lab_df, rt_df)

        print(f"Saving aligned data to {args.output}...")
        aligned_df.to_excel(args.output, index=False)
        print("Done.")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
