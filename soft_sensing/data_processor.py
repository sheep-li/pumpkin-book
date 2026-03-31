import pandas as pd
import numpy as np

def find_time_column(df):
    time_keywords = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
    for col in df.columns:
        if any(keyword in str(col).lower() for keyword in time_keywords):
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except:
                pass
    return None

def align_data(lab_df, rt_df):
    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    if not lab_time_col or not rt_time_col:
        raise ValueError("Could not find time column in one or both dataframes.")

    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    merged_df = pd.merge_asof(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, direction='nearest')

    merged_df = merged_df.ffill().bfill()
    return merged_df, lab_time_col

def select_features(train_df, target_col):
    numeric_df = train_df.select_dtypes(include=[np.number])
    if target_col not in numeric_df.columns:
        # If target isn't numeric, we can't do pearson.
        # But for soft sensing it usually is.
        pass

    correlations = numeric_df.corr()[target_col].abs()
    selected_features = correlations[correlations > 0.1].index.tolist()
    if target_col in selected_features:
        selected_features.remove(target_col)
    return selected_features

def split_data(df):
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    return train_df, val_df, test_df
