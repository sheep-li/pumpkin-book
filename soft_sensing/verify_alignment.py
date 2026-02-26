import pandas as pd
import sys

def verify():
    aligned_file = 'soft_sensing/aligned_result.xlsx'
    lab_file = 'soft_sensing/lab_data.xlsx'

    try:
        df_aligned = pd.read_excel(aligned_file)
        df_lab = pd.read_excel(lab_file)
    except FileNotFoundError:
        print(f"Error: Could not find output file {aligned_file}")
        sys.exit(1)

    print(f"Aligned Rows: {len(df_aligned)}")
    print(f"Lab Rows: {len(df_lab)}")

    if len(df_aligned) != len(df_lab):
        print("Error: Row count mismatch!")
        sys.exit(1)

    expected_cols = ['Timestamp', 'Lab_Value', 'Process_Temp', 'Process_Pressure']
    if not all(col in df_aligned.columns for col in expected_cols):
        print(f"Error: Missing columns in aligned data. Found: {df_aligned.columns}")
        sys.exit(1)

    print("Verification Successful: Row count matches and columns are present.")

if __name__ == "__main__":
    verify()
