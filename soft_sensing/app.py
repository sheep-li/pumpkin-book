import gradio as gr
import pandas as pd
import numpy as np
import os
import tempfile
from soft_sensing.data_processor import align_data, split_data
from soft_sensing.feature_selector import select_features
from soft_sensing.models import train_evaluate_svr, train_evaluate_pls, train_evaluate_lstm

def process_data(lab_file, rt_file, target_name):
    # Handle gradual file inputs depending on gradio version (either string or object)
    lab_path = lab_file if isinstance(lab_file, str) else getattr(lab_file, 'name', str(lab_file))
    rt_path = rt_file if isinstance(rt_file, str) else getattr(rt_file, 'name', str(rt_file))

    if not lab_path or not rt_path:
        return None, "Please upload both laboratory and real-time data files."

    try:
        lab_df = pd.read_excel(lab_path)
        rt_df = pd.read_excel(rt_path)

        merged_df = align_data(lab_df, rt_df)

        if target_name not in merged_df.columns:
            numeric_cols = merged_df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                target_name = numeric_cols[-1]
            else:
                return None, "No numeric columns found for target."

        train_df, val_df, test_df = split_data(merged_df)
        features = select_features(train_df, target_name)

        if len(features) == 0:
            return None, "No features selected with absolute correlation > 0.1."

        X_train, y_train = train_df[features], train_df[target_name]
        X_val, y_val = val_df[features], val_df[target_name]
        X_test, y_test = test_df[features], test_df[target_name]

        _, svr_preds, svr_rmse, _ = train_evaluate_svr(X_train, y_train, X_val, y_val, X_test, y_test)
        _, pls_preds, pls_rmse, _ = train_evaluate_pls(X_train, y_train, X_val, y_val, X_test, y_test)
        _, lstm_preds, lstm_rmse, _ = train_evaluate_lstm(X_train, y_train, X_val, y_val, X_test, y_test)

        output_df = test_df.copy()
        output_df['SVR_Predictions'] = svr_preds
        output_df['PLS_Predictions'] = pls_preds
        output_df['LSTM_Predictions'] = lstm_preds

        metrics_df = pd.DataFrame({
            'Model': ['SVR', 'PLS', 'LSTM'],
            'Test_RMSE': [svr_rmse, pls_rmse, lstm_rmse]
        })

        # Save to temp file
        temp_dir = tempfile.gettempdir()
        out_path = os.path.join(temp_dir, "soft_sensing_results.xlsx")

        with pd.ExcelWriter(out_path) as writer:
            output_df.to_excel(writer, sheet_name='Test_Predictions', index=False)
            metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

        metrics_str = f"SVR RMSE: {svr_rmse:.4f}\nPLS RMSE: {pls_rmse:.4f}\nLSTM RMSE: {lstm_rmse:.4f}"
        return out_path, metrics_str

    except Exception as e:
        return None, f"Error processing data: {str(e)}"


with gr.Blocks(title="Soft Sensing Pipeline") as demo:
    gr.Markdown("# Soft Sensing Data Alignment and Modeling Pipeline")

    with gr.Row():
        lab_file = gr.File(label="Upload Laboratory Data (.xlsx)", file_types=[".xlsx"])
        rt_file = gr.File(label="Upload Real-Time Data (.xlsx)", file_types=[".xlsx"])

    target_name = gr.Textbox(label="Target Column Name", value="target", placeholder="Enter the name of the target column in Lab Data")

    process_btn = gr.Button("Run Pipeline", variant="primary")

    with gr.Row():
        output_file = gr.File(label="Download Results (.xlsx)", interactive=False)
        metrics_output = gr.Textbox(label="Evaluation Metrics", lines=4, interactive=False)

    process_btn.click(
        fn=process_data,
        inputs=[lab_file, rt_file, target_name],
        outputs=[output_file, metrics_output]
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0")
