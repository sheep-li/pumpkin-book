import pandas as pd
import numpy as np

def generate_mock_data():
    # 1. Generate Real-time Data (1000 samples, every 1 minute)
    num_rt_samples = 1000
    rt_times = pd.date_range("2023-01-01 00:00:00", periods=num_rt_samples, freq="1min")

    # Let's create some features
    x1 = np.sin(np.linspace(0, 20, num_rt_samples)) + np.random.normal(0, 0.1, num_rt_samples)
    x2 = np.cos(np.linspace(0, 20, num_rt_samples)) + np.random.normal(0, 0.1, num_rt_samples)
    x3 = x1 * 0.5 + x2 * 0.5 + np.random.normal(0, 0.05, num_rt_samples)
    noise = np.random.normal(0, 1, num_rt_samples) # Uncorrelated feature

    rt_df = pd.DataFrame({
        "time": rt_times,
        "feature_1": x1,
        "feature_2": x2,
        "feature_3": x3,
        "noise_feature": noise
    })

    # 2. Generate Lab Data (sparse target, every 10 minutes)
    num_lab_samples = num_rt_samples // 10
    lab_times = pd.date_range("2023-01-01 00:05:00", periods=num_lab_samples, freq="10min")

    # Target is functionally related to x1 and x2
    # We will compute the exact value at these times based on our functions to make it correlated
    lab_x1 = np.sin(np.linspace(0, 20, num_rt_samples))[5::10] # approximate sampling
    lab_x2 = np.cos(np.linspace(0, 20, num_rt_samples))[5::10]
    target = 2 * lab_x1 - 1.5 * lab_x2 + np.random.normal(0, 0.1, num_lab_samples)

    lab_df = pd.DataFrame({
        "timestamp": lab_times,
        "target": target
    })

    rt_df.to_excel("rt_data.xlsx", index=False)
    lab_df.to_excel("lab_data.xlsx", index=False)
    print("Mock data generated: rt_data.xlsx and lab_data.xlsx")

if __name__ == "__main__":
    generate_mock_data()
