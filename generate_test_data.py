import pandas as pd
import numpy as np

def generate_data():
    # 1. Generate Real-time Data (High frequency, e.g., every 1 minute)
    # 10 days of data = 14400 minutes
    periods_rt = 14400

    rt_dates = pd.date_range(start="2023-01-01 00:00:00", periods=periods_rt, freq="min") # 1 minute freq

    # Create some features, some random, some with patterns
    np.random.seed(42)
    feature1 = np.sin(np.linspace(0, 50, periods_rt)) + np.random.normal(0, 0.1, periods_rt)
    feature2 = np.cos(np.linspace(0, 100, periods_rt)) * 2 + np.random.normal(0, 0.2, periods_rt)
    feature3 = np.random.normal(50, 5, periods_rt) # Noise feature
    feature4 = feature1 * 1.5 + feature2 * 0.5 + np.random.normal(0, 0.1, periods_rt) # Highly correlated to a potential target

    rt_df = pd.DataFrame({
        'timestamp': rt_dates,
        'Temp_Sensor1': feature1,
        'Pressure_Sensor2': feature2,
        'Flow_Sensor3': feature3,
        'Level_Sensor4': feature4
    })

    rt_df.to_excel("rt_data.xlsx", index=False)
    print("Generated rt_data.xlsx with shape:", rt_df.shape)

    # 2. Generate Lab Data (Low frequency, e.g., every 4 hours)
    # From the same time period, 10 days * 6 samples/day = 60 samples
    periods_lab = 60

    # Add a little random offset to lab timestamps so they don't perfectly align with minutes
    # (to test the merge_asof backward logic properly)
    lab_dates = pd.date_range(start="2023-01-01 01:15:30", periods=periods_lab, freq="4h")

    # Let the target variable be a function of the real-time features at approximately those times
    # We will approximate the values at these times
    target_values = []
    for dt in lab_dates:
        # Find closest past time in rt_df
        closest_rt = rt_df[rt_df['timestamp'] <= dt].iloc[-1]

        # Target is a function of feature1 and feature2 plus some noise
        # This means feature1, feature2, and feature4 should have high correlation
        t_val = closest_rt['Temp_Sensor1'] * 3 + closest_rt['Pressure_Sensor2'] * (-1.5) + np.random.normal(0, 0.5)
        target_values.append(t_val)

    lab_df = pd.DataFrame({
        'sample_time': lab_dates,
        'Target_Concentration': target_values,
        'Lab_Notes': ['OK'] * periods_lab # Some text column to test ignoring non-numeric
    })

    lab_df.to_excel("lab_data.xlsx", index=False)
    print("Generated lab_data.xlsx with shape:", lab_df.shape)

if __name__ == "__main__":
    generate_data()
