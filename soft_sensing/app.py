import gradio as gr
import numpy as np
import os
from soft_sensing.data_processor import align_data
from soft_sensing.pipeline import run_pipeline

def process_files(lab_file, rt_file):
    # Handle Gradio file input which can be string or object
    lab_path = lab_file if isinstance(lab_file, str) else getattr(lab_file, 'name', str(lab_file))
    rt_path = rt_file if isinstance(rt_file, str) else getattr(rt_file, 'name', str(rt_file))

    output_path = "pipeline_output.xlsx"

    try:
        merged_df, time_col = align_data(lab_path, rt_path)

        numeric_cols = merged_df.select_dtypes(include=[np.number]).columns
        target_col = None
        for col in numeric_cols:
            if col != time_col:
                target_col = col
                break

        if not target_col:
            return "Could not determine target column.", None

        results, metrics = run_pipeline(merged_df, time_col, target_col, output_path)

        metrics_str = "\n".join([f"{k}: {v:.4f}" for k, v in metrics.items()])

        return f"Pipeline completed successfully!\n\nMetrics:\n{metrics_str}", output_path

    except Exception as e:
        return f"Error: {str(e)}", None

with gr.Blocks(title="Soft Sensing Pipeline") as app:
    gr.Markdown("# Soft Sensing Pipeline")
    gr.Markdown("Upload laboratory and real-time data to run the pipeline.")

    with gr.Row():
        lab_input = gr.File(label="Laboratory Data (Excel)")
        rt_input = gr.File(label="Real-time Data (Excel)")

    btn = gr.Button("Run Pipeline")

    output_text = gr.Textbox(label="Output")
    output_file = gr.File(label="Download Results")

    btn.click(fn=process_files, inputs=[lab_input, rt_input], outputs=[output_text, output_file])

if __name__ == "__main__":
    app.launch()
