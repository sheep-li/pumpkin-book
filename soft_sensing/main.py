import argparse
import sys
from soft_sensing.data_processor import align_data

def main():
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing.")
    parser.add_argument("lab_data", help="Path to the laboratory data Excel file (.xlsx)")
    parser.add_argument("rt_data", help="Path to the real-time data Excel file (.xlsx)")
    parser.add_argument("-o", "--output", help="Path to the output aligned Excel file (.xlsx)", default="aligned_data.xlsx")

    args = parser.parse_args()

    try:
        print(f"Aligning {args.lab_data} and {args.rt_data}...")
        align_data(args.lab_data, args.rt_data, args.output)
        print(f"Successfully aligned data and saved to {args.output}")
    except Exception as e:
        print(f"Error aligning data: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
