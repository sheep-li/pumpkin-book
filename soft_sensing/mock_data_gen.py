import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_data():
    # Set random seed for reproducibility
    np.random.seed(42)

    # 1. Generate Process Data (High Frequency) - Every 1 minute
    start_time = datetime(2023, 1, 1, 0, 0, 0)
    end_time = datetime(2023, 1, 5, 0, 0, 0) # 4 days
    process_time_range = pd.date_range(start=start_time, end=end_time, freq='1min')

    n_process = len(process_time_range)
    # Generate 10 feature variables (X1...X10)
    process_data = {
        'Timestamp': process_time_range
    }
    for i in range(1, 11):
        # Create some patterns: sin waves + noise
        freq = 0.01 * i
        process_data[f'X{i}'] = np.sin(np.arange(n_process) * freq) + np.random.normal(0, 0.1, n_process)

    process_df = pd.DataFrame(process_data)
    process_df.to_excel('soft_sensing/process_data.xlsx', index=False)
    print(f"Generated process_data.xlsx with {n_process} rows.")

    # 2. Generate Lab Data (Low Frequency) - Every 4 hours, but somewhat irregular
    lab_time_range = pd.date_range(start=start_time, end=end_time, freq='4h')

    # Introduce some randomness to the timestamps (± 30 mins)
    random_offsets = np.random.randint(-30, 30, len(lab_time_range))
    lab_timestamps = [t + timedelta(minutes=int(offset)) for t, offset in zip(lab_time_range, random_offsets)]

    n_lab = len(lab_timestamps)

    # Generate Target variable (Y) dependent on X1 and X2 from roughly same time
    # To simulate dependency, we'll pick values from process_df near these timestamps
    y_values = []
    for ts in lab_timestamps:
        # Find closest process timestamp
        nearest_idx = process_df['Timestamp'].searchsorted(ts)
        # Handle edge cases
        if nearest_idx >= len(process_df):
            nearest_idx = len(process_df) - 1

        # Simple linear relationship: Y = 2*X1 + 3*X2 - 0.5*X5 + noise
        row = process_df.iloc[nearest_idx]
        y = 2 * row['X1'] + 3 * row['X2'] - 0.5 * row['X5'] + np.random.normal(0, 0.2)
        y_values.append(y)

    lab_df = pd.DataFrame({
        'Timestamp': lab_timestamps,
        'Y_target': y_values
    })
    lab_df.to_excel('soft_sensing/lab_data.xlsx', index=False)
    print(f"Generated lab_data.xlsx with {n_lab} rows.")

if __name__ == "__main__":
    generate_data()
