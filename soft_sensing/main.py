import argparse
import pandas as pd
from soft_sensing.data_processor import align_data

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Data Alignment CLI")
    parser.add_argument("lab_data_file", help="Path to the laboratory data Excel file")
    parser.add_argument("rt_data_file", help="Path to the real-time data Excel file")
    parser.add_argument("-o", "--output", required=True, help="Path for the output Excel file")
    parser.add_argument("-t", "--target", help="Optional target column name")

    args = parser.parse_args()

    print(f"Loading laboratory data from {args.lab_data_file}...")
    lab_df = pd.read_excel(args.lab_data_file)

    print(f"Loading real-time data from {args.rt_data_file}...")
    rt_df = pd.read_excel(args.rt_data_file)

    print("Aligning data...")
    try:
        merged_df = align_data(lab_df, rt_df)
        print(f"Successfully aligned data. Merged shape: {merged_df.shape}")

        if args.target:
            if args.target not in merged_df.columns:
                print(f"Warning: Target column '{args.target}' not found in merged data.")
            else:
                print(f"Target column '{args.target}' confirmed in merged data.")

        print(f"Saving to {args.output}...")
        merged_df.to_excel(args.output, index=False)
        print("Done.")
    except Exception as e:
        print(f"Error during alignment: {e}")

if __name__ == "__main__":
    main()
