import argparse
import pandas as pd
from soft_sensing.data_processor import align_data

def main():
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data for soft sensing.")
    parser.add_argument("lab_file", help="Path to the laboratory data Excel file")
    parser.add_argument("rt_file", help="Path to the real-time data Excel file")
    parser.add_argument("-o", "--output", default="aligned_data.xlsx", help="Output file path (default: aligned_data.xlsx)")

    # -t is required by some context docs but for data alignment it might not be strictly used in processing, just accepting it to be compliant.
    parser.add_argument("-t", "--target", help="Target column (optional for data alignment alone)")

    args = parser.parse_args()

    print(f"Loading laboratory data from {args.lab_file}...")
    lab_df = pd.read_excel(args.lab_file)
    print(f"Loading real-time data from {args.rt_file}...")
    rt_df = pd.read_excel(args.rt_file)

    print("Aligning data...")
    aligned_df = align_data(lab_df, rt_df)

    print(f"Saving aligned data to {args.output}...")
    aligned_df.to_excel(args.output, index=False)
    print("Done!")

if __name__ == "__main__":
    main()
