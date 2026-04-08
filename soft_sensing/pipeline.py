import pandas as pd
import numpy as np
import torch
from sklearn.metrics import root_mean_squared_error
from soft_sensing.models import train_svr, train_pls, train_lstm, create_sequences, LSTMModel

def split_data(df, time_col):
    """Sequentially split data into 70% train, 15% val, 15% test."""
    df = df.sort_values(by=time_col).reset_index(drop=True)

    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    return train_df, val_df, test_df

def select_features(train_df, target_col):
    """Select features based on Pearson correlation on training set."""
    # Filter strictly to numeric columns
    numeric_df = train_df.select_dtypes(include=[np.number])

    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column '{target_col}' must be numeric.")

    correlations = numeric_df.corr()[target_col].abs()

    # Select features with correlation > 0.1, excluding the target itself
    selected_features = correlations[correlations > 0.1].index.tolist()
    if target_col in selected_features:
        selected_features.remove(target_col)

    return selected_features

def run_pipeline(merged_df, time_col, target_col, output_file):
    # 1. Split data
    train_df, val_df, test_df = split_data(merged_df, time_col)

    # 2. Feature selection
    features = select_features(train_df, target_col)
    if not features:
        raise ValueError("No features selected (all correlations <= 0.1).")

    X_train = train_df[features]
    y_train = train_df[target_col]
    X_val = val_df[features]
    y_val = val_df[target_col]
    X_test = test_df[features]
    y_test = test_df[target_col]

    # 3. Train models
    print("Training SVR...")
    svr_model = train_svr(X_train, y_train, X_val, y_val)
    print("Training PLS...")
    pls_model = train_pls(X_train, y_train, X_val, y_val)
    print("Training LSTM...")
    lstm_state, lstm_params, lstm_scaler = train_lstm(X_train, y_train, X_val, y_val)

    # 4. Evaluation and Predictions
    results = pd.DataFrame()
    results['Time'] = test_df[time_col]
    results['True_Value'] = y_test.values

    metrics = {}

    # SVR
    if svr_model:
        svr_preds = svr_model.predict(X_test)
        results['SVR_Prediction'] = svr_preds
        metrics['SVR_RMSE'] = root_mean_squared_error(y_test, svr_preds)

    # PLS
    if pls_model:
        pls_preds = pls_model.predict(X_test).flatten()
        results['PLS_Prediction'] = pls_preds
        metrics['PLS_RMSE'] = root_mean_squared_error(y_test, pls_preds)

    # LSTM
    if lstm_state and lstm_params and lstm_scaler:
        seq_length = lstm_params['seq_length']

        # Need to include end of val_df to create sequences for the start of test_df
        val_tail = val_df.tail(seq_length)[features]
        combined_X = pd.concat([val_tail, X_test])
        combined_y = pd.concat([val_df.tail(seq_length)[target_col], y_test])

        # Scale
        combined_X_scaled = pd.DataFrame(lstm_scaler.transform(combined_X), columns=combined_X.columns)

        X_seq_test, y_seq_test = create_sequences(combined_X_scaled, combined_y, seq_length)

        if len(X_seq_test) > 0:
            X_tensor_test = torch.tensor(X_seq_test, dtype=torch.float32)

            lstm_model = LSTMModel(input_size=len(features), hidden_size=lstm_params['hidden_size'])
            lstm_model.load_state_dict(lstm_state)
            lstm_model.eval()

            with torch.no_grad():
                lstm_preds = lstm_model(X_tensor_test).numpy().flatten()

            # Note: sequences are created such that we have len(test_df) predictions
            if len(lstm_preds) == len(test_df):
                results['LSTM_Prediction'] = lstm_preds
                metrics['LSTM_RMSE'] = root_mean_squared_error(y_test, lstm_preds)

    # 5. Export to Excel
    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        results.to_excel(writer, sheet_name='Test_Predictions', index=False)
        metrics_df = pd.DataFrame(list(metrics.items()), columns=['Metric', 'Value'])
        metrics_df.to_excel(writer, sheet_name='Test_Metrics', index=False)

        # Save feature information
        pd.DataFrame({'Selected_Features': features}).to_excel(writer, sheet_name='Features', index=False)

    return results, metrics
