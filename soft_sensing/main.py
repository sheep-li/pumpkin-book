import argparse
import sys
import os

# Add the parent directory of 'soft_sensing' to the python path
# so we can easily import the module regardless of how the script is run
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from soft_sensing.data_processor import align_data

def main():
    parser = argparse.ArgumentParser(description="Soft sensing data alignment tool.")
    parser.add_argument("lab_data", help="Path to laboratory data file (.xlsx)")
    parser.add_argument("rt_data", help="Path to real-time data file (.xlsx)")
    parser.add_argument("-o", "--output", required=True, help="Path to output file (.xlsx)")

    args = parser.parse_args()

    print(f"Aligning {args.lab_data} and {args.rt_data}...")
    try:
        align_data(args.lab_data, args.rt_data, args.output)
        print(f"Alignment successful. Output saved to {args.output}")
    except Exception as e:
        print(f"Error during alignment: {e}")

if __name__ == "__main__":
    main()
