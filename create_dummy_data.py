import pandas as pd
import numpy as np

# Create lab data (infrequent)
lab_time = pd.date_range('2023-01-01', periods=100, freq='10min')
lab_df = pd.DataFrame({
    'time': lab_time,
    'target_var': np.sin(np.linspace(0, 10, 100)) + np.random.normal(0, 0.1, 100)
})
lab_df.to_excel('dummy_lab.xlsx', index=False)

# Create real-time data (frequent)
rt_time = pd.date_range('2023-01-01', periods=1000, freq='1min')
rt_df = pd.DataFrame({
    'Timestamp': rt_time,
    'feature1': np.sin(np.linspace(0, 10, 1000)) + np.random.normal(0, 0.05, 1000), # highly correlated
    'feature2': np.cos(np.linspace(0, 10, 1000)), # slightly correlated
    'feature3': np.random.normal(0, 1, 1000) # random
})
rt_df.to_excel('dummy_rt.xlsx', index=False)
