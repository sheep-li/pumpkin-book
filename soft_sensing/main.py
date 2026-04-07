import argparse
from soft_sensing.data_processor import align_data

def main():
    parser = argparse.ArgumentParser(description="Align laboratory data with real-time data for soft sensing tasks.")
    parser.add_argument("lab_data", help="Path to the laboratory data Excel file (.xlsx).")
    parser.add_argument("rt_data", help="Path to the real-time data Excel file (.xlsx).")
    parser.add_argument("-o", "--output", help="Path to save the merged output Excel file (.xlsx).", required=True)

    args = parser.parse_args()

    try:
        print(f"Aligning laboratory data from '{args.lab_data}' with real-time data from '{args.rt_data}'...")
        align_data(args.lab_data, args.rt_data, args.output)
        print(f"Alignment successful. Merged data saved to '{args.output}'.")
    except Exception as e:
        print(f"Error during data alignment: {e}")

if __name__ == "__main__":
    main()
