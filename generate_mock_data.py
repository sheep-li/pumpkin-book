import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Create synthetic high-frequency Real-Time data
rt_time = [datetime(2023, 1, 1) + timedelta(minutes=i*10) for i in range(1000)]
df_rt = pd.DataFrame({'timestamp': rt_time})

# Create 5 features
for i in range(5):
    df_rt[f'sensor_{i}'] = np.sin(np.linspace(0, 100, 1000) + i) + np.random.normal(0, 0.1, 1000)

df_rt.to_excel('test_rt_data.xlsx', index=False)
print("Created test_rt_data.xlsx")

# Create synthetic low-frequency Lab data
lab_time = [datetime(2023, 1, 1) + timedelta(hours=i*2) for i in range(100)]
df_lab = pd.DataFrame({'时间': lab_time})

# Lab target variable (has strong correlation with some sensor features)
# We align lab data to sensor 0 and sensor 2
true_lab_vals = []
for t in lab_time:
    # Find closest RT index
    idx = (df_rt['timestamp'] <= t).sum() - 1
    if idx >= 0:
        val = 2.0 * df_rt.iloc[idx]['sensor_0'] - 1.5 * df_rt.iloc[idx]['sensor_2'] + np.random.normal(0, 0.5)
    else:
        val = np.nan
    true_lab_vals.append(val)

df_lab['lab_target'] = true_lab_vals
df_lab = df_lab.dropna()
df_lab.to_excel('test_lab_data.xlsx', index=False)
print("Created test_lab_data.xlsx")
