import pandas as pd
import numpy as np

# Lab data (sparse, base)
lab_time = pd.date_range("2023-01-01 10:00:00", periods=5, freq="15min")
lab_data = pd.DataFrame({
    'timestamp': lab_time,
    'lab_feature_1': np.random.rand(5),
    'lab_feature_2': np.random.rand(5) * 10
})
lab_data.to_excel('sample_lab.xlsx', index=False)

# Real-time data (dense)
rt_time = pd.date_range("2023-01-01 09:55:00", periods=40, freq="1min")
rt_data = pd.DataFrame({
    '日期': rt_time, # Using a different common time column name
    'rt_feature_1': np.random.rand(40) * 100,
    'rt_feature_2': np.random.rand(40) - 0.5
})
rt_data.to_excel('sample_rt.xlsx', index=False)

print("Generated sample_lab.xlsx and sample_rt.xlsx")
