import argparse
from soft_sensing.data_processor import align_data

def main():
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data for soft sensing tasks.")
    parser.add_argument('lab_data_file', type=str, help="Path to the laboratory data Excel file (.xlsx)")
    parser.add_argument('rt_data_file', type=str, help="Path to the real-time data Excel file (.xlsx)")
    parser.add_argument('-o', '--output', type=str, required=True, help="Path to the output aligned Excel file (.xlsx)")

    args = parser.parse_args()

    align_data(args.lab_data_file, args.rt_data_file, args.output)

if __name__ == "__main__":
    main()
