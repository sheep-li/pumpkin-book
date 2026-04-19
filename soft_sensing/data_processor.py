import pandas as pd
from typing import Optional

def find_time_column(df: pd.DataFrame) -> Optional[str]:
    # 1. Check for datetime types
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check common headers
    common_headers = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_headers:
            return col

    # 3. Parse first 10 rows (excluding numeric columns first)
    non_numeric_cols = df.select_dtypes(exclude=['number']).columns
    for col in non_numeric_cols:
        try:
            pd.to_datetime(df[col].head(10), errors='raise')
            return col
        except (ValueError, TypeError):
            continue

    return None

def align_data(lab_df: pd.DataFrame, rt_df: pd.DataFrame) -> pd.DataFrame:
    lab_time_col = find_time_column(lab_df)
    rt_time_col = find_time_column(rt_df)

    if not lab_time_col:
        raise ValueError("Could not detect time column in laboratory data.")
    if not rt_time_col:
        raise ValueError("Could not detect time column in real-time data.")

    # Convert to datetime and sort
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Merge asof
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward'
    )

    merged_df = merged_df.dropna().reset_index(drop=True)
    return merged_df
