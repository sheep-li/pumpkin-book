import gradio as gr
import pandas as pd
import tempfile
import os
from soft_sensing.data_processor import align_data, split_data, select_features
from soft_sensing.models import run_models, save_results

def process_data(lab_file, rt_file, target_col):
    # Handle Gradio file inputs (string path vs File object)
    lab_path = lab_file if isinstance(lab_file, str) else getattr(lab_file, 'name', str(lab_file))
    rt_path = rt_file if isinstance(rt_file, str) else getattr(rt_file, 'name', str(rt_file))

    try:
        merged_df, time_col = align_data(lab_path, rt_path)

        train_df, val_df, test_df = split_data(merged_df, target_col)

        features = select_features(train_df, target_col, time_col, threshold=0.1)

        results, test_predictions = run_models(train_df, val_df, test_df, features, target_col)

        # Save output file
        temp_dir = tempfile.mkdtemp()
        output_path = os.path.join(temp_dir, "results.xlsx")
        save_results(test_predictions, results, output_path)

        results_str = "\n".join([f"{model}: {rmse:.4f}" for model, rmse in results.items()])

        return output_path, f"Pipeline executed successfully!\n\nTest RMSE:\n{results_str}"

    except Exception as e:
        return None, f"Error: {str(e)}"

with gr.Blocks() as app:
    gr.Markdown("# Soft Sensing Data Alignment and Modeling")

    with gr.Row():
        lab_input = gr.File(label="Upload Laboratory Data (Excel)")
        rt_input = gr.File(label="Upload Real-Time Data (Excel)")

    target_input = gr.Textbox(label="Target Column Name", value="target")

    submit_btn = gr.Button("Run Pipeline")

    with gr.Row():
        output_file = gr.File(label="Download Results (Excel)")
        output_text = gr.Textbox(label="Status & Metrics", lines=10)

    submit_btn.click(
        fn=process_data,
        inputs=[lab_input, rt_input, target_input],
        outputs=[output_file, output_text]
    )

if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7860)
