import pandas as pd
import numpy as np

def _find_time_column(df):
    time_keywords = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
    for col in df.columns:
        if str(col).lower() in time_keywords:
            return col
    return None

def load_and_align_data(lab_file, rt_file):
    df_lab = pd.read_excel(lab_file)
    df_rt = pd.read_excel(rt_file)

    lab_time_col = _find_time_column(df_lab)
    rt_time_col = _find_time_column(df_rt)

    if not lab_time_col or not rt_time_col:
        raise ValueError("Could not automatically detect time columns in the data files.")

    # Ensure datetime type
    df_lab[lab_time_col] = pd.to_datetime(df_lab[lab_time_col])
    df_rt[rt_time_col] = pd.to_datetime(df_rt[rt_time_col])

    # Sort by time for merge_asof
    df_lab = df_lab.sort_values(by=lab_time_col)
    df_rt = df_rt.sort_values(by=rt_time_col)

    # Perform nearest backward/forward soft merge matching timestamps
    aligned_df = pd.merge_asof(
        df_lab, df_rt,
        left_on=lab_time_col, right_on=rt_time_col,
        direction='nearest'
    )

    return aligned_df

def feature_selection_and_split(df, target_col, top_k=10):
    # Separate numeric columns for correlation
    numeric_df = df.select_dtypes(include=[np.number])
    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column '{target_col}' must be numeric.")

    # Calculate Pearson correlation with the target column
    correlations = numeric_df.corrwith(numeric_df[target_col]).abs()

    # Drop the target column itself from the features list
    correlations = correlations.drop(target_col, errors='ignore')

    # Select top k features
    selected_features = correlations.nlargest(top_k).index.tolist()

    print(f"Selected {top_k} features based on correlation: {selected_features}")

    # Prepare the final dataframe with selected features and the target
    final_df = df[selected_features + [target_col]].dropna()

    X = final_df[selected_features].values
    y = final_df[target_col].values

    # Sequential split for time series: 70% train, 15% validation, 15% test
    n = len(final_df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    return (X_train, y_train), (X_val, y_val), (X_test, y_test), selected_features
