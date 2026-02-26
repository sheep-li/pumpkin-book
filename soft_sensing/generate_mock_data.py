import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_data():
    # Base start time
    start_time = datetime(2023, 1, 1, 8, 0, 0)

    # Lab Data: 24 samples, one every hour
    lab_times = [start_time + timedelta(hours=i) for i in range(24)]
    lab_data = {
        'Timestamp': lab_times,
        'Lab_Value': np.random.rand(24) * 100
    }
    df_lab = pd.DataFrame(lab_data)

    # Real-time Data: 1440 samples, one every minute
    # Starting slightly earlier and ending later to cover full range
    rt_times = [start_time - timedelta(minutes=30) + timedelta(minutes=i) for i in range(24*60 + 60)]
    rt_data = {
        'Timestamp': rt_times,
        'Process_Temp': np.random.normal(150, 5, len(rt_times)),
        'Process_Pressure': np.random.normal(10, 1, len(rt_times))
    }
    df_rt = pd.DataFrame(rt_data)

    # Save to Excel
    df_lab.to_excel('soft_sensing/lab_data.xlsx', index=False)
    df_rt.to_excel('soft_sensing/realtime_data.xlsx', index=False)

    print("Generated soft_sensing/lab_data.xlsx and soft_sensing/realtime_data.xlsx")

if __name__ == "__main__":
    generate_data()
