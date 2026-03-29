import argparse
import sys
import os

from soft_sensing.data_processor import align_data

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Data Alignment and Modeling CLI")
    parser.add_argument("lab_data_file", help="Path to the laboratory Excel file")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file")
    parser.add_argument("-o", "--output_file", required=True, help="Output aligned data to this Excel file")

    args = parser.parse_args()

    if not os.path.exists(args.lab_data_file):
        print(f"Error: Laboratory file '{args.lab_data_file}' not found.")
        sys.exit(1)

    if not os.path.exists(args.rt_data_file):
        print(f"Error: Real-time data file '{args.rt_data_file}' not found.")
        sys.exit(1)

    try:
        print(f"Aligning {args.lab_data_file} and {args.rt_data_file}...")
        align_data(args.lab_data_file, args.rt_data_file, args.output_file)
    except Exception as e:
        print(f"An error occurred during alignment: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
