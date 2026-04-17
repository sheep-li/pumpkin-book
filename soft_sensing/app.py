import gradio as gr
import os
import pandas as pd
from soft_sensing.data_processor import load_and_align_data, feature_selection
from soft_sensing.pipeline import evaluate_pipeline

def process_files(lab_file, rt_file, target_col):
    if lab_file is None or rt_file is None:
        return None, "Please upload both laboratory and real-time data files."

    lab_path = lab_file if isinstance(lab_file, str) else getattr(lab_file, 'name', str(lab_file))
    rt_path = rt_file if isinstance(rt_file, str) else getattr(rt_file, 'name', str(rt_file))

    output_path = "output_results.xlsx"

    try:
        merged_df, time_col = load_and_align_data(lab_path, rt_path)
        selected_features = feature_selection(merged_df, target_col, time_col)

        if not selected_features:
            return None, "No features selected. Check correlation threshold or data."

        evaluate_pipeline(merged_df, selected_features, target_col, output_path)

        return output_path, "Processing complete! Download your results below."
    except Exception as e:
        return None, f"An error occurred: {str(e)}"

with gr.Blocks(title="Soft Sensing Data Alignment & ML Pipeline") as app:
    gr.Markdown("# Soft Sensing Data Alignment & ML Pipeline")
    gr.Markdown("Upload your laboratory and real-time data (Excel format), specify the target column, and get the merged and evaluated results.")

    with gr.Row():
        lab_upload = gr.File(label="Laboratory Data (.xlsx)", file_types=[".xlsx"])
        rt_upload = gr.File(label="Real-time Data (.xlsx)", file_types=[".xlsx"])

    target_input = gr.Textbox(label="Target Column Name", placeholder="e.g., Target_Var")

    process_btn = gr.Button("Process & Evaluate", variant="primary")

    output_msg = gr.Textbox(label="Status")
    output_file = gr.File(label="Download Results (.xlsx)")

    process_btn.click(
        fn=process_files,
        inputs=[lab_upload, rt_upload, target_input],
        outputs=[output_file, output_msg]
    )

if __name__ == "__main__":
    app.launch()
