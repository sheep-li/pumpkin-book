import argparse
import pandas as pd
from soft_sensing.data_processor import align_data

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Data Alignment CLI")
    parser.add_argument("lab_data", help="Path to laboratory data Excel file (.xlsx)")
    parser.add_argument("rt_data", help="Path to real-time data Excel file (.xlsx)")
    parser.add_argument("-o", "--output", default="merged_output.xlsx", help="Path to output merged Excel file")
    parser.add_argument("-t", "--target", help="Optional target column name")

    args = parser.parse_args()

    print(f"Loading laboratory data from {args.lab_data}...")
    lab_df = pd.read_excel(args.lab_data)

    print(f"Loading real-time data from {args.rt_data}...")
    rt_df = pd.read_excel(args.rt_data)

    print("Aligning data...")
    merged_df = align_data(lab_df, rt_df)

    print(f"Saving merged data to {args.output}...")
    merged_df.to_excel(args.output, index=False)
    print("Done!")

if __name__ == "__main__":
    main()
