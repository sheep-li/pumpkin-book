import argparse
import sys
from soft_sensing.data_processor import align_data

def main():
    parser = argparse.ArgumentParser(description="Soft sensing task: Align laboratory and real-time data using nearest timestamps.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data Excel file (.xlsx)")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file (.xlsx)")
    parser.add_argument("-o", "--output", required=True, help="Path for the output Excel file (.xlsx)")

    args = parser.parse_args()

    try:
        merged_df = align_data(args.lab_data_file, args.rt_data_file)

        print(f"Saving aligned data to {args.output}...")
        merged_df.to_excel(args.output, index=False)
        print("Done!")

    except Exception as e:
        print(f"Error during data alignment: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
