import pandas as pd
import numpy as np

# Generate fake real-time data
np.random.seed(42)
rt_times = pd.date_range('2023-01-01 00:00:00', periods=1000, freq='10min') # Every 10 mins
rt_df = pd.DataFrame({
    'timestamp': rt_times,
    'temp': np.random.normal(100, 5, 1000),
    'pressure': np.random.normal(50, 2, 1000),
    'flow': np.random.normal(20, 1, 1000)
})
rt_df.to_excel('rt_data.xlsx', index=False)

# Generate fake lab data
lab_times = pd.date_range('2023-01-01 02:00:00', periods=50, freq='4h') # Every 4 hours
# Target variable is somewhat correlated to the rolling mean of the flow
y = rt_df.set_index('timestamp')['flow'].rolling(window='4h').mean().reindex(lab_times, method='nearest').values.copy()
y += np.random.normal(0, 0.5, 50)

lab_df = pd.DataFrame({
    'lab_time': lab_times,
    'quality_metric': y
})
lab_df.to_excel('lab_data.xlsx', index=False)

print("Generated lab_data.xlsx and rt_data.xlsx")