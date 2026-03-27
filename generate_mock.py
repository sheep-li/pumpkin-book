import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def create_mock_data():
    # 1. Laboratory Data (sparse, maybe every hour)
    base_time = datetime(2023, 1, 1, 0, 0, 0)
    lab_times = [base_time + timedelta(hours=i) for i in range(24)]
    lab_df = pd.DataFrame({
        '时间': lab_times,
        'Target_Variable': np.random.rand(24) * 100
    })
    lab_df.to_excel('lab_data_mock.xlsx', index=False)

    # 2. Real-time Data (frequent, maybe every 10 minutes)
    rt_times = [base_time + timedelta(minutes=i*10) for i in range(24 * 6)]
    rt_df = pd.DataFrame({
        'Timestamp': rt_times,
        'Sensor_1': np.random.rand(24 * 6) * 10,
        'Sensor_2': np.random.rand(24 * 6) * 50
    })
    rt_df.to_excel('rt_data_mock.xlsx', index=False)

if __name__ == "__main__":
    create_mock_data()
    print("Mock data generated: lab_data_mock.xlsx, rt_data_mock.xlsx")
