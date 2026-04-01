import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Create mock lab data (sparse)
lab_times = [datetime(2023, 1, 1, 8, 0), datetime(2023, 1, 1, 12, 0), datetime(2023, 1, 1, 16, 0)]
lab_df = pd.DataFrame({
    'Time': lab_times,
    'TargetVar': [10.5, 11.2, 10.8]
})
lab_df.to_excel('lab_mock.xlsx', index=False)

# Create mock real-time data (frequent)
rt_times = [datetime(2023, 1, 1, 7, 50) + timedelta(minutes=15*i) for i in range(40)]
rt_df = pd.DataFrame({
    'timestamp': rt_times,
    'Sensor1': np.random.randn(40),
    'Sensor2': np.random.randn(40) * 2
})
rt_df.to_excel('rt_mock.xlsx', index=False)

print("Mock files created.")
