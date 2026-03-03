import pandas as pd
import numpy as np

def generate_mock_data():
    # Real-time data (high frequency, e.g., every 10 minutes)
    rt_dates = pd.date_range(start="2023-01-01 00:00", end="2023-01-05 00:00", freq="10min")
    n_rt = len(rt_dates)

    # Generate some features
    f1 = np.sin(np.linspace(0, 10, n_rt)) + np.random.normal(0, 0.1, n_rt)
    f2 = np.cos(np.linspace(0, 10, n_rt)) + np.random.normal(0, 0.1, n_rt)
    f3 = np.linspace(0, 5, n_rt) + np.random.normal(0, 0.5, n_rt)

    rt_df = pd.DataFrame({
        'timestamp': rt_dates,
        'Temp': f1,
        'Pressure': f2,
        'Flow': f3
    })

    # Lab data (low frequency, e.g., every 4 hours)
    lab_dates = pd.date_range(start="2023-01-01 02:00", end="2023-01-04 22:00", freq="4h")
    n_lab = len(lab_dates)

    # Find matching indices in RT data to create target related to features
    target_vals = []
    for ld in lab_dates:
        # closest rt date before or equal to ld
        closest_rt_idx = rt_df[rt_df['timestamp'] <= ld].index[-1]

        # Target is a linear combo of features at that time + noise
        t_val = 2.0 * rt_df.loc[closest_rt_idx, 'Temp'] - 1.5 * rt_df.loc[closest_rt_idx, 'Pressure'] + 0.5 * rt_df.loc[closest_rt_idx, 'Flow'] + np.random.normal(0, 0.2)
        target_vals.append(t_val)

    lab_df = pd.DataFrame({
        'LabTime': lab_dates,
        'TargetYield': target_vals,
        'IrrelevantFeature': np.random.normal(0, 1, n_lab)
    })

    rt_df.to_excel("rt_mock.xlsx", index=False)
    lab_df.to_excel("lab_mock.xlsx", index=False)
    print("Generated rt_mock.xlsx and lab_mock.xlsx")

if __name__ == "__main__":
    generate_mock_data()
