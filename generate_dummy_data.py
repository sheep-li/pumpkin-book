import pandas as pd
import numpy as np

# Create dummy real-time data (high frequency, e.g., every 10 seconds)
rt_times = pd.date_range('2023-01-01 00:00:00', '2023-01-01 02:00:00', freq='10s')
rt_data = pd.DataFrame({
    'timestamp': rt_times,
    'var1': np.random.randn(len(rt_times)),
    'var2': np.random.randn(len(rt_times)) * 2,
    'var3': np.random.randn(len(rt_times)) + 5
})

# Create dummy lab data (low frequency, e.g., every 15 minutes)
lab_times = pd.date_range('2023-01-01 00:15:00', '2023-01-01 02:00:00', freq='15min')
# target_val depends on var1 and var2
# Since we don't have exactly the same time, we'll just create some correlated target
lab_data = pd.DataFrame({
    'timestamp': lab_times,
    'target_col': np.random.randn(len(lab_times))
})

# To make correlation work, we will just use a simple target
# Let's align them first
aligned = pd.merge_asof(lab_data, rt_data, on='timestamp', direction='backward')

# Re-create target so it has correlation with var1
aligned['target_col'] = aligned['var1'] * 1.5 + aligned['var2'] * 0.5 + np.random.randn(len(aligned)) * 0.1

lab_data_to_save = aligned[['timestamp', 'target_col']]
rt_data.to_excel('rt_data_test.xlsx', index=False)
lab_data_to_save.to_excel('lab_data_test.xlsx', index=False)

print("Generated dummy test data.")
