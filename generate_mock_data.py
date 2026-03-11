import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Create some mock realtime data (e.g. sensor readings every 5 minutes)
np.random.seed(42)
start_time = datetime(2023, 1, 1, 0, 0)
rt_times = [start_time + timedelta(minutes=5*i) for i in range(1000)]
rt_data = {
    'time': rt_times,
    'sensor1': np.sin(np.linspace(0, 50, 1000)) + np.random.normal(0, 0.1, 1000),
    'sensor2': np.cos(np.linspace(0, 50, 1000)) + np.random.normal(0, 0.1, 1000),
    'sensor3': np.linspace(0, 10, 1000) + np.random.normal(0, 0.5, 1000)
}
df_rt = pd.DataFrame(rt_data)
df_rt.to_excel('test_rt_data.xlsx', index=False)

# Create some mock lab data (e.g. lab results every ~1 hour, slightly noisy time)
lab_times = [start_time + timedelta(minutes=60*i + np.random.randint(-5, 5)) for i in range(80)]
# The target variable we want to predict is some combination of sensor1 and sensor2 with noise
# We compute it here exactly at lab times (since it's a lab result)
lab_data = {
    'time': lab_times,
    'target_quality': []
}

for t in lab_times:
    # find closest rt time index
    idx = (df_rt['time'] - t).abs().idxmin()
    val = 2.0 * df_rt.loc[idx, 'sensor1'] - 1.5 * df_rt.loc[idx, 'sensor2'] + np.random.normal(0, 0.2)
    lab_data['target_quality'].append(val)

df_lab = pd.DataFrame(lab_data)
df_lab.to_excel('test_lab_data.xlsx', index=False)

print("Mock data generated: test_rt_data.xlsx and test_lab_data.xlsx")
