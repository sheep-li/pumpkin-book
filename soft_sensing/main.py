import argparse
import pandas as pd
from soft_sensing.data_processor import align_data
import sys

def main():
    parser = argparse.ArgumentParser(description="Soft sensing data alignment tool for lab and real-time data.")
    parser.add_argument("lab_data", help="Path to the laboratory data Excel file (.xlsx)")
    parser.add_argument("rt_data", help="Path to the real-time data Excel file (.xlsx)")
    parser.add_argument("-o", "--output", required=True, help="Path for the output Excel file (.xlsx)")

    args = parser.parse_args()

    print(f"Reading lab data from {args.lab_data}...")
    try:
        lab_df = pd.read_excel(args.lab_data)
    except Exception as e:
        print(f"Error reading lab data: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Reading real-time data from {args.rt_data}...")
    try:
        rt_df = pd.read_excel(args.rt_data)
    except Exception as e:
        print(f"Error reading real-time data: {e}", file=sys.stderr)
        sys.exit(1)

    print("Aligning data...")
    try:
        merged_df = align_data(lab_df, rt_df)
    except Exception as e:
        print(f"Error during data alignment: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Saving aligned data to {args.output}...")
    try:
        merged_df.to_excel(args.output, index=False)
        print("Data alignment and save complete!")
    except Exception as e:
        print(f"Error saving output data: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
