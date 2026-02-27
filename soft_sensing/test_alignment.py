import pandas as pd
import numpy as np
import os
import sys

# Add current directory to path so we can import align_data
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from align_data import align_data
except ImportError:
    # Try relative import if running from root
    sys.path.append('soft_sensing')
    from align_data import align_data

def create_mock_data():
    lab_file = 'soft_sensing/mock_lab_data.xlsx'
    rt_file = 'soft_sensing/mock_rt_data.xlsx'

    # Lab data: low frequency (every hour)
    lab_dates = pd.date_range(start='2024-01-01 08:00', periods=5, freq='h')
    lab_data = {
        'timestamp': lab_dates,
        'lab_value': np.random.rand(5) * 10
    }
    lab_df = pd.DataFrame(lab_data)
    lab_df.to_excel(lab_file, index=False)

    # Realtime data: high frequency (every minute)
    # Start a bit earlier so we have coverage
    rt_dates = pd.date_range(start='2024-01-01 07:55', periods=300, freq='min')
    rt_data = {
        'time': rt_dates,
        'sensor1': np.random.rand(300) * 100,
        'sensor2': np.random.rand(300) * 50
    }
    rt_df = pd.DataFrame(rt_data)
    rt_df.to_excel(rt_file, index=False)

    return lab_file, rt_file, lab_df, rt_df

def verify_alignment(lab_file, rt_file, output_file, lab_df, rt_df):
    print("Running alignment...")
    try:
        align_data(lab_file, rt_file, output_file)
    except Exception as e:
        print(f"Alignment failed with exception: {e}")
        return False

    if not os.path.exists(output_file):
        print(f"FAILED: Output file {output_file} was not created.")
        return False

    print("Verifying output...")
    aligned_df = pd.read_excel(output_file)

    # 1. Check row count matches lab data
    if len(aligned_df) != len(lab_df):
        print(f"FAILED: Row count mismatch. Expected {len(lab_df)}, got {len(aligned_df)}")
        return False

    # 2. Check timestamps match
    # Convert to datetime to be sure
    aligned_times = pd.to_datetime(aligned_df['timestamp'])
    lab_times = pd.to_datetime(lab_df['timestamp'])

    # Check that for each row, the timestamp matches
    for i in range(len(lab_df)):
        if aligned_times.iloc[i] != lab_times.iloc[i]:
            print(f"FAILED: Timestamp mismatch at row {i}.")
            print(f"Expected: {lab_times.iloc[i]}, Got: {aligned_times.iloc[i]}")
            return False

    # 3. Check specific values for the first sample
    sample_idx = 0
    lab_time = lab_times.iloc[sample_idx]

    # Find expected realtime row manually
    rt_times = pd.to_datetime(rt_df['time'])
    candidates = rt_df[rt_times <= lab_time]

    if candidates.empty:
        print(f"WARNING: No realtime data found <= {lab_time}. This might be expected if lab data starts before realtime data.")
    else:
        expected_rt_row = candidates.iloc[-1]
        aligned_row = aligned_df.iloc[sample_idx]

        # Check sensor1
        val_aligned = aligned_row['sensor1']
        val_expected = expected_rt_row['sensor1']

        if abs(val_aligned - val_expected) > 1e-6:
             print(f"FAILED: Sensor1 value mismatch at {lab_time}.")
             print(f"Expected: {val_expected}, Got: {val_aligned}")
             return False

    print("PASSED: Alignment verification successful.")
    return True

if __name__ == "__main__":
    lab_file = 'soft_sensing/mock_lab_data.xlsx'
    rt_file = 'soft_sensing/mock_rt_data.xlsx'
    output_file = 'soft_sensing/aligned_data.xlsx'

    try:
        lab_file, rt_file, lab_df, rt_df = create_mock_data()

        success = verify_alignment(lab_file, rt_file, output_file, lab_df, rt_df)

        # Clean up
        if os.path.exists(lab_file): os.remove(lab_file)
        if os.path.exists(rt_file): os.remove(rt_file)
        if os.path.exists(output_file): os.remove(output_file)

        if not success:
            sys.exit(1)

    except Exception as e:
        print(f"An error occurred during testing: {e}")
        # Clean up even on error
        if os.path.exists(lab_file): os.remove(lab_file)
        if os.path.exists(rt_file): os.remove(rt_file)
        if os.path.exists(output_file): os.remove(output_file)
        sys.exit(1)
