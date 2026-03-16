import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_mock_data():
    # Set seed for reproducibility
    np.random.seed(42)

    # 1. Generate real-time data (high frequency, e.g., every minute)
    start_time = datetime(2023, 1, 1, 0, 0, 0)
    rt_times = [start_time + timedelta(minutes=i) for i in range(1000)]

    # 5 sensor features
    T1 = np.sin(np.linspace(0, 10, 1000)) + np.random.normal(0, 0.1, 1000)
    T2 = np.cos(np.linspace(0, 10, 1000)) + np.random.normal(0, 0.1, 1000)
    P1 = T1 * 2 + np.random.normal(0, 0.5, 1000)
    F1 = T2 * 1.5 + np.random.normal(0, 0.5, 1000)
    # A random noise feature that shouldn't be selected
    Noise = np.random.normal(0, 1, 1000)

    rt_df = pd.DataFrame({
        'timestamp': rt_times,
        'Temp1': T1,
        'Temp2': T2,
        'Pressure1': P1,
        'Flow1': F1,
        'Noise': Noise
    })

    # 2. Generate lab data (low frequency, e.g., every 15 minutes)
    # Target variable will be a function of T1, T2, P1 with some delay/noise
    lab_times = [start_time + timedelta(minutes=i*15) for i in range(60)]

    # We'll just sample from the RT indices corresponding to lab times and add noise
    # The actual physical relationship
    target_values = []
    for t in lab_times:
        # Find closest rt index
        idx = min(range(len(rt_times)), key=lambda i: abs(rt_times[i] - t))
        # Target = 3*T1 + 2*P1 + noise
        val = 3 * T1[idx] + 2 * P1[idx] + np.random.normal(0, 0.2)
        target_values.append(val)

    lab_df = pd.DataFrame({
        'Date_Time': lab_times,
        'Product_Quality': target_values
    })

    # Save to Excel
    rt_df.to_excel('mock_rt_data.xlsx', index=False)
    lab_df.to_excel('mock_lab_data.xlsx', index=False)

    print("Mock data generated: 'mock_rt_data.xlsx' and 'mock_lab_data.xlsx'")

if __name__ == "__main__":
    generate_mock_data()
