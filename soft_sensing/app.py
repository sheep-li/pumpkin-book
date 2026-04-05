import gradio as gr
import pandas as pd
import tempfile
import os
from soft_sensing.data_processor import process_and_align_data

def process_files(lab_file, rt_file):
    if lab_file is None or rt_file is None:
        return "Please upload both Excel files."

    try:
        merged_df, _ = process_and_align_data(lab_file.name, rt_file.name)

        # Save merged dataframe to a temporary Excel file
        temp_dir = tempfile.mkdtemp()
        output_path = os.path.join(temp_dir, "merged_data.xlsx")
        merged_df.to_excel(output_path, index=False)

        return output_path
    except Exception as e:
        return str(e)

with gr.Blocks(title="Soft Sensing Data Alignment") as app:
    gr.Markdown("# Soft Sensing Data Alignment Tool")
    gr.Markdown("Upload laboratory data and real-time data in Excel format. The tool will align them by time and output a merged `.xlsx` file.")

    with gr.Row():
        with gr.Column():
            lab_input = gr.File(label="Laboratory Data (.xlsx)", file_types=[".xlsx"])
            rt_input = gr.File(label="Real-time Data (.xlsx)", file_types=[".xlsx"])
            align_btn = gr.Button("Align Data")

        with gr.Column():
            output_file = gr.File(label="Merged Data Output (.xlsx)")

    align_btn.click(fn=process_files, inputs=[lab_input, rt_input], outputs=output_file)

if __name__ == "__main__":
    app.launch()
