import argparse
import sys
import os
from soft_sensing.data_processor import align_data

def main():
    parser = argparse.ArgumentParser(description="Soft sensing data alignment tool.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data Excel file")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file")
    parser.add_argument("-o", "--output", dest="output_file", required=True, help="Path for the output merged Excel file")

    args = parser.parse_args()

    if not os.path.exists(args.lab_data_file):
        print(f"Error: Laboratory data file not found at {args.lab_data_file}")
        sys.exit(1)

    if not os.path.exists(args.rt_data_file):
        print(f"Error: Real-time data file not found at {args.rt_data_file}")
        sys.exit(1)

    try:
        print(f"Aligning data from {args.lab_data_file} and {args.rt_data_file}...")
        output_path = align_data(args.lab_data_file, args.rt_data_file, args.output_file)
        print(f"Data successfully aligned and saved to {output_path}")
    except Exception as e:
        print(f"Error during alignment: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
