import pandas as pd
import numpy as np

# Real-time data (high frequency, e.g. every 1 minute)
rt_dates = pd.date_range(start='2023-01-01 00:00:00', periods=1000, freq='min')
rt_data = {
    'Timestamp': rt_dates,
    'Sensor_1': np.random.normal(100, 10, 1000),
    'Sensor_2': np.random.normal(50, 5, 1000),
    'Sensor_3': np.linspace(0, 100, 1000) + np.random.normal(0, 2, 1000), # highly correlated to target
    'Sensor_4': np.random.uniform(0, 1, 1000)
}
rt_df = pd.DataFrame(rt_data)
rt_df.to_excel('rt_data.xlsx', index=False)

# Lab data (low frequency, e.g. every 30 minutes)
lab_dates = pd.date_range(start='2023-01-01 00:00:00', periods=30, freq='30min')
lab_data = {
    'Lab_Time': lab_dates,
    # Target value depends somewhat on Sensor_3, with noise
    'Target_Property': np.linspace(10, 60, 30) + np.random.normal(0, 1, 30),
    'Other_Lab_Prop': np.random.normal(1, 0.1, 30)
}
lab_df = pd.DataFrame(lab_data)
lab_df.to_excel('lab_data.xlsx', index=False)

print("Dummy datasets created: lab_data.xlsx, rt_data.xlsx")
