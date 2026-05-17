import pandas as pd

df1 = pd.DataFrame({'time': pd.to_datetime(['2020-01-01', '2020-01-02']), 'val1': [1, 2]})
df2 = pd.DataFrame({'time': pd.to_datetime(['2020-01-01', '2020-01-02']), 'val2': [3, 4]})

res = pd.merge_asof(df1, df2, left_on='time', right_on='time', direction='backward', suffixes=('', '_rt'))
print(res.columns)

df1 = pd.DataFrame({'time1': pd.to_datetime(['2020-01-01', '2020-01-02']), 'val1': [1, 2]})
df2 = pd.DataFrame({'time2': pd.to_datetime(['2020-01-01', '2020-01-02']), 'val2': [3, 4]})

res2 = pd.merge_asof(df1, df2, left_on='time1', right_on='time2', direction='backward', suffixes=('', '_rt'))
print(res2.columns)
