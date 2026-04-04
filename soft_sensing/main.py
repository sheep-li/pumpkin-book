import argparse
from soft_sensing.data_processor import align_data

def main():
    parser = argparse.ArgumentParser(description="Soft sensing data alignment tool. Aligns laboratory data and real-time data based on time.")
    parser.add_argument("lab_data_file", help="Path to the laboratory data excel file.")
    parser.add_argument("rt_data_file", help="Path to the real-time data excel file.")
    parser.add_argument("-o", "--output", dest="output_file", required=True, help="Path for the output excel file.")

    args = parser.parse_args()

    try:
        align_data(args.lab_data_file, args.rt_data_file, args.output_file)
    except Exception as e:
        print(f"Error during alignment: {e}")
        exit(1)

if __name__ == "__main__":
    main()
