import numpy as np
import pandas as pd

from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import root_mean_squared_error
import itertools

def sequential_split(df, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    Sequentially splits time-series data into training, validation, and testing sets.
    """
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    return train_df, val_df, test_df

def optimize_svr(X_train, y_train, X_val, y_val):
    best_rmse = float('inf')
    best_model = None

    C_values = [0.1, 1, 10]
    gamma_values = ['scale', 'auto', 0.1, 1]

    for C, gamma in itertools.product(C_values, gamma_values):
        model = Pipeline([
            ('scaler', StandardScaler()),
            ('svr', SVR(C=C, gamma=gamma))
        ])
        model.fit(X_train, y_train)

        preds = model.predict(X_val)
        rmse = root_mean_squared_error(y_val, preds)

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model

    return best_model, best_rmse

def optimize_pls(X_train, y_train, X_val, y_val):
    best_rmse = float('inf')
    best_model = None

    n_components_list = [1, 2, 3, 4, 5]

    for n_components in n_components_list:
        if n_components > X_train.shape[1]:
            continue

        model = Pipeline([
            ('scaler', StandardScaler()),
            ('pls', PLSRegression(n_components=n_components))
        ])
        model.fit(X_train, y_train)

        preds = model.predict(X_val).flatten()
        rmse = root_mean_squared_error(y_val, preds)

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model

    return best_model, best_rmse
