import pandas as pd
import numpy as np

# Create mock lab data
dates = pd.date_range('2023-01-01', periods=100, freq='D')
lab_df = pd.DataFrame({
    'timestamp': dates,
    'target': np.random.rand(100) * 10
})

# Create mock real-time data with higher frequency
rt_dates = pd.date_range('2023-01-01', periods=2400, freq='H')
rt_df = pd.DataFrame({
    'timestamp': rt_dates,
    'sensor1': np.random.rand(2400) * 100,
    'sensor2': np.random.rand(2400) * 50,
    'sensor3': np.random.rand(2400) * 10, # Add a few features
})

# Add some correlation to sensor1
rt_df.loc[rt_df.index % 24 == 0, 'sensor1'] += lab_df['target'].values * 5

lab_df.to_excel('test_lab.xlsx', index=False)
rt_df.to_excel('test_rt.xlsx', index=False)
print("Mock data generated.")
