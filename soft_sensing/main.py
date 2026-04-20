import sys
import os
import argparse

# Add the parent directory to sys.path to allow absolute imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from soft_sensing.data_processor import align_data

def main():
    parser = argparse.ArgumentParser(description="Soft sensing data alignment tool")
    parser.add_argument("lab_data_file", help="Path to the laboratory data Excel file (.xlsx)")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file (.xlsx)")
    parser.add_argument("-o", "--output", default="aligned_data.xlsx", help="Path to the output aligned Excel file (.xlsx)")

    args = parser.parse_args()

    print(f"Aligning {args.rt_data_file} to {args.lab_data_file}...")
    try:
        aligned_df = align_data(args.lab_data_file, args.rt_data_file)
        aligned_df.to_excel(args.output, index=False)
        print(f"Alignment successful. Output saved to {args.output}")
    except Exception as e:
        print(f"Error during alignment: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
