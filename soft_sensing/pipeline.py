import pandas as pd
from soft_sensing.data_processor import load_and_align_data, split_data
from soft_sensing.models import train_svr, train_pls, train_lstm

def run_pipeline(lab_path, rt_path, target_col, output_path):
    print("Loading and aligning data...")
    merged_df, time_col = load_and_align_data(lab_path, rt_path)

    print("Splitting data and selecting features...")
    (X_train, y_train), (X_val, y_val), (X_test, y_test), selected_features, test_df = split_data(merged_df, target_col)
    print(f"Selected features: {selected_features}")

    results = pd.DataFrame({
        time_col: test_df[time_col].values,
        f"{target_col}_True": y_test
    })

    metrics = []

    print("Training and evaluating SVR...")
    preds_svr, rmse_svr = train_svr(X_train, y_train, X_val, y_val, X_test, y_test)
    results['SVR_Pred'] = preds_svr
    metrics.append({'Model': 'SVR', 'RMSE': rmse_svr})
    print(f"SVR RMSE: {rmse_svr:.4f}")

    print("Training and evaluating PLS...")
    preds_pls, rmse_pls = train_pls(X_train, y_train, X_val, y_val, X_test, y_test)
    results['PLS_Pred'] = preds_pls
    metrics.append({'Model': 'PLS', 'RMSE': rmse_pls})
    print(f"PLS RMSE: {rmse_pls:.4f}")

    print("Training and evaluating LSTM...")
    preds_lstm, rmse_lstm = train_lstm(X_train, y_train, X_val, y_val, X_test, y_test)
    results['LSTM_Pred'] = preds_lstm
    metrics.append({'Model': 'LSTM', 'RMSE': rmse_lstm})
    print(f"LSTM RMSE: {rmse_lstm:.4f}")

    metrics_df = pd.DataFrame(metrics)

    print(f"Saving results to {output_path}...")
    with pd.ExcelWriter(output_path) as writer:
        results.to_excel(writer, sheet_name='Test_Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print("Done!")
    return output_path
