import argparse
import pandas as pd
from soft_sensing.data_processor import align_data

def main():
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data for soft sensing.")
    parser.add_argument("lab_data", help="Path to the laboratory data Excel file")
    parser.add_argument("rt_data", help="Path to the real-time data Excel file")
    parser.add_argument("-o", "--output", default="aligned_output.xlsx", help="Path to save the aligned output Excel file")

    args = parser.parse_args()

    try:
        print(f"Reading laboratory data from: {args.lab_data}")
        lab_df = pd.read_excel(args.lab_data)

        print(f"Reading real-time data from: {args.rt_data}")
        rt_df = pd.read_excel(args.rt_data)

        print("Aligning data...")
        merged_df = align_data(lab_df, rt_df)

        print(f"Saving aligned data to: {args.output}")
        merged_df.to_excel(args.output, index=False)
        print("Done!")
    except Exception as e:
        print(f"Error: {str(e)}")

if __name__ == "__main__":
    main()
