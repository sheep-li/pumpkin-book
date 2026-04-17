import unittest
import pandas as pd
from datetime import datetime, timedelta
from soft_sensing.data_processor import find_time_column, align_data

class TestDataProcessor(unittest.TestCase):
    def test_find_time_column(self):
        # Test datetime detection
        df1 = pd.DataFrame({'val': [1, 2], 'my_time': pd.to_datetime(['2023-01-01', '2023-01-02'])})
        self.assertEqual(find_time_column(df1), 'my_time')

        # Test string name detection
        df2 = pd.DataFrame({'timestamp': ['2023-01-01', '2023-01-02'], 'val': [1, 2]})
        self.assertEqual(find_time_column(df2), 'timestamp')

        df3 = pd.DataFrame({'时间': ['2023-01-01', '2023-01-02'], 'val': [1, 2]})
        self.assertEqual(find_time_column(df3), '时间')

        # Test parsing detection
        df4 = pd.DataFrame({'val': [1, 2], 'random_col': ['2023-01-01 10:00:00', '2023-01-01 11:00:00']})
        self.assertEqual(find_time_column(df4), 'random_col')

        # Test no time column
        df5 = pd.DataFrame({'val': [1, 2], 'col': ['a', 'b']})
        self.assertIsNone(find_time_column(df5))

    def test_align_data(self):
        rt_times = [datetime(2023, 1, 1, 0, i) for i in range(10)]
        rt_df = pd.DataFrame({
            'timestamp': rt_times,
            'temp': range(10)
        })

        # Lab times: at 2 mins and 5 mins
        lab_times = [datetime(2023, 1, 1, 0, 2, 30), datetime(2023, 1, 1, 0, 5, 30)]
        lab_df = pd.DataFrame({
            'date': lab_times,
            'quality': [100, 200]
        })

        merged_df = align_data(lab_df, rt_df)

        # Backward merge means lab at 2:30 gets RT at 2:00 (temp=2)
        # lab at 5:30 gets RT at 5:00 (temp=5)
        self.assertEqual(len(merged_df), 2)
        self.assertEqual(merged_df.iloc[0]['temp'], 2)
        self.assertEqual(merged_df.iloc[1]['temp'], 5)
        self.assertEqual(merged_df.iloc[0]['quality'], 100)
        self.assertEqual(merged_df.iloc[1]['quality'], 200)

if __name__ == '__main__':
    unittest.main()
