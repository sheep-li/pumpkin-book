import argparse
import sys
from soft_sensing.pipeline import run_pipeline

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Data Alignment and Modeling")
    parser.add_argument("lab_data_file", help="Path to the laboratory data .xlsx file")
    parser.add_argument("rt_data_file", help="Path to the real-time data .xlsx file")
    parser.add_argument("-o", "--output", required=True, help="Path for the output .xlsx file")
    parser.add_argument("-t", "--target", required=True, help="Target column name")

    args = parser.parse_args()

    try:
        run_pipeline(args.lab_data_file, args.rt_data_file, args.target, args.output)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
