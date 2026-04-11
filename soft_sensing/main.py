import argparse
from soft_sensing.data_processor import align_data

def main():
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data for soft sensing.")
    parser.add_argument('lab_data_file', help="Path to the laboratory data Excel file")
    parser.add_argument('rt_data_file', help="Path to the real-time data Excel file")
    parser.add_argument('-o', '--output', required=True, help="Path for the output aligned Excel file")
    parser.add_argument('-t', '--target', help="Target column name (optional)")

    args = parser.parse_args()

    print(f"Aligning data from {args.lab_data_file} and {args.rt_data_file}...")
    try:
        df_merged = align_data(args.lab_data_file, args.rt_data_file)

        # Save output
        df_merged.to_excel(args.output, index=False)
        print(f"Data successfully aligned and saved to {args.output}")

    except Exception as e:
        print(f"Error during alignment: {e}")

if __name__ == "__main__":
    main()
