import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVR
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error
from sklearn.base import BaseEstimator, RegressorMixin
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

class OptimizedModel(BaseEstimator, RegressorMixin):
    def __init__(self, model_type='pls', params=None):
        self.model_type = model_type
        self.params = params if params else {}
        self.model = None
        self.best_params_ = None

    def fit(self, X, y, X_val=None, y_val=None):
        """
        Fits the model and performs hyperparameter optimization.
        """
        if self.model_type == 'pls':
            self._fit_pls(X, y)
        elif self.model_type == 'svr':
            self._fit_svr(X, y)
        elif self.model_type == 'lstm':
            self._fit_lstm(X, y, X_val, y_val)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        return self

    def predict(self, X):
        if self.model_type == 'lstm':
            # Reshape for LSTM if necessary (samples, timesteps, features)
            # Assuming X is (samples, features) -> (samples, 1, features)
            X_reshaped = np.expand_dims(X, axis=1)
            return self.model.predict(X_reshaped, verbose=0).flatten()
        elif self.model_type == 'pls':
            return self.model.predict(X).flatten()
        else:
            # SVR returns 1D array by default
            return self.model.predict(X)

    def _fit_pls(self, X, y):
        print("Optimizing PLS...")
        # Define parameter grid
        param_grid = {
            'n_components': np.arange(1, min(X.shape[1], 10) + 1)
        }
        pls = PLSRegression()
        # Use GridSearchCV with cross-validation
        grid = GridSearchCV(pls, param_grid, cv=5, scoring='neg_root_mean_squared_error')
        grid.fit(X, y)

        self.best_params_ = grid.best_params_
        self.model = grid.best_estimator_
        print(f"PLS Best Params: {self.best_params_}")

    def _fit_svr(self, X, y):
        print("Optimizing SVR...")
        # Define parameter grid
        param_grid = {
            'C': [0.1, 1, 10, 100],
            'gamma': ['scale', 'auto', 0.1, 0.01],
            'epsilon': [0.01, 0.1, 0.5]
        }
        svr = SVR(kernel='rbf')
        grid = GridSearchCV(svr, param_grid, cv=5, scoring='neg_root_mean_squared_error')
        grid.fit(X, y)

        self.best_params_ = grid.best_params_
        self.model = grid.best_estimator_
        print(f"SVR Best Params: {self.best_params_}")

    def _fit_lstm(self, X, y, X_val, y_val):
        print("Optimizing LSTM...")

        # Determine train/val split for internal tuning if not provided
        if X_val is None or y_val is None:
            # If no validation set provided, split X/y
            split = int(len(X) * 0.8)
            X_train, y_train = X[:split], y[:split]
            X_v, y_v = X[split:], y[split:]
        else:
            X_train, y_train = X, y
            X_v, y_v = X_val, y_val

        # Reshape inputs for LSTM: (samples, time_steps, features)
        # Here we treat each sample as a single time step of feature vector
        X_train_reshaped = np.expand_dims(X_train, axis=1)
        X_v_reshaped = np.expand_dims(X_v, axis=1)

        input_dim = X_train.shape[1]

        # Hyperparameters to search
        units_options = [16, 32, 64]
        lr_options = [0.001, 0.01]
        batch_size_options = [16, 32]

        best_rmse = float('inf')
        best_model = None
        best_config = {}

        # Simple Grid Search Loop
        for units in units_options:
            for lr in lr_options:
                for batch_size in batch_size_options:
                    # Build model
                    model = Sequential()
                    model.add(Input(shape=(1, input_dim)))
                    # Use activation='tanh' (default) or 'relu'. 'relu' can be unstable but powerful.
                    model.add(LSTM(units, activation='tanh'))
                    model.add(Dense(1))

                    model.compile(optimizer=Adam(learning_rate=lr), loss='mse')

                    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

                    try:
                        history = model.fit(
                            X_train_reshaped, y_train,
                            validation_data=(X_v_reshaped, y_v),
                            epochs=30, # Reduced epochs for speed in this demo
                            batch_size=batch_size,
                            callbacks=[early_stop],
                            verbose=0
                        )

                        # Evaluate on validation
                        preds = model.predict(X_v_reshaped, verbose=0).flatten()
                        rmse = np.sqrt(mean_squared_error(y_v, preds))

                        if rmse < best_rmse:
                            best_rmse = rmse
                            best_model = model
                            best_config = {'units': units, 'learning_rate': lr, 'batch_size': batch_size}
                    except Exception as e:
                        print(f"LSTM Training failed for config {units}, {lr}, {batch_size}: {e}")

        self.model = best_model
        self.best_params_ = best_config
        print(f"LSTM Best Params: {self.best_params_} with Validation RMSE: {best_rmse}")


if __name__ == "__main__":
    # Test models
    from sklearn.datasets import make_regression
    X, y = make_regression(n_samples=100, n_features=5, noise=0.1, random_state=42)

    # PLS
    print("\n--- Testing PLS ---")
    pls = OptimizedModel('pls')
    pls.fit(X, y)
    print("PLS Test Prediction:", pls.predict(X[:5]))

    # SVR
    print("\n--- Testing SVR ---")
    svr = OptimizedModel('svr')
    svr.fit(X, y)
    print("SVR Test Prediction:", svr.predict(X[:5]))

    # LSTM
    print("\n--- Testing LSTM ---")
    lstm = OptimizedModel('lstm')
    lstm.fit(X, y) # Will use internal split for val
    print("LSTM Test Prediction:", lstm.predict(X[:5]))
