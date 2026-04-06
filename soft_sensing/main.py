import argparse
import pandas as pd
from soft_sensing.data_processor import align_data

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Data Alignment CLI")
    parser.add_argument("lab_data", help="Path to the laboratory data Excel file")
    parser.add_argument("rt_data", help="Path to the real-time data Excel file")
    parser.add_argument("-o", "--output", required=True, help="Path to save the aligned output Excel file")

    args = parser.parse_args()

    try:
        print(f"Loading laboratory data from {args.lab_data}...")
        lab_df = pd.read_excel(args.lab_data)

        print(f"Loading real-time data from {args.rt_data}...")
        rt_df = pd.read_excel(args.rt_data)

        print("Aligning data...")
        aligned_df = align_data(lab_df, rt_df)

        print(f"Saving aligned data to {args.output}...")
        aligned_df.to_excel(args.output, index=False)
        print("Data alignment completed successfully.")

    except Exception as e:
        print(f"Error during data alignment: {e}")

if __name__ == "__main__":
    main()
