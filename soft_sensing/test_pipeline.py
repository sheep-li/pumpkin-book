import pandas as pd
import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def create_mock_data():
    """
    Creates mock lab.xlsx and realtime.xlsx for testing the pipeline.
    """
    logging.info("Generating mock data...")
    np.random.seed(42)

    # 1. Create realtime data (high frequency, e.g., every 10 seconds)
    realtime_ts = pd.date_range("2023-01-01 00:00:00", "2023-01-02 00:00:00", freq="10s")
    n_realtime = len(realtime_ts)

    # Create some features. Make 'sensor_1' highly correlated with target
    sensor_1 = np.sin(np.linspace(0, 100, n_realtime)) + np.random.normal(0, 0.1, n_realtime)
    sensor_2 = np.cos(np.linspace(0, 50, n_realtime)) + np.random.normal(0, 0.1, n_realtime)
    sensor_3 = np.random.normal(0, 1, n_realtime)  # Uncorrelated noise

    df_realtime = pd.DataFrame({
        '时间': realtime_ts,
        'sensor_1': sensor_1,
        'sensor_2': sensor_2,
        'sensor_3': sensor_3
    })

    # 2. Create lab data (low frequency, e.g., every 1 hour)
    lab_ts = pd.date_range("2023-01-01 01:00:00", "2023-01-01 23:00:00", freq="1h")
    n_lab = len(lab_ts)

    # Target values (we will simulate it being strongly related to sensor_1)
    # To do this accurately, we sample sensor_1 at lab_ts

    # Let's find the indices in realtime data corresponding to lab timestamps
    target_values = []
    for ts in lab_ts:
        idx = np.argmin(np.abs(realtime_ts - ts))
        # target = 2 * sensor_1 + sensor_2 + noise
        val = 2.0 * sensor_1[idx] + sensor_2[idx] + np.random.normal(0, 0.05)
        target_values.append(val)

    df_lab = pd.DataFrame({
        'timestamp': lab_ts,
        'target_quality': target_values
    })

    logging.info("Saving to lab.xlsx and realtime.xlsx...")
    df_lab.to_excel("lab.xlsx", index=False)
    df_realtime.to_excel("realtime.xlsx", index=False)
    logging.info("Mock data generated successfully.")

if __name__ == "__main__":
    create_mock_data()
