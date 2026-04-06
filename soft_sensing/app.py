import gradio as gr
import pandas as pd
import tempfile
import os
from soft_sensing.data_processor import align_data

def process_files(lab_file, rt_file):
    if lab_file is None or rt_file is None:
        return None, "Please upload both laboratory and real-time data files."

    try:
        lab_df = pd.read_excel(lab_file.name)
        rt_df = pd.read_excel(rt_file.name)

        aligned_df, _ = align_data(lab_df, rt_df)

        # Save to temporary file
        fd, temp_path = tempfile.mkstemp(suffix='.xlsx')
        os.close(fd)

        aligned_df.to_excel(temp_path, index=False)
        return temp_path, "Data alignment successful! You can download the merged file below."
    except Exception as e:
        return None, f"An error occurred during processing: {str(e)}"

def create_ui():
    with gr.Blocks(title="Soft Sensing Data Alignment") as app:
        gr.Markdown("# Soft Sensing Data Alignment")
        gr.Markdown("Upload your laboratory data (sparse) and real-time data (frequent) in Excel (.xlsx) format. The tool will automatically detect timestamps, align the data backward in time, and provide a merged dataset for download.")

        with gr.Row():
            with gr.Column():
                lab_input = gr.File(label="Laboratory Data (.xlsx)", file_types=[".xlsx"])
                rt_input = gr.File(label="Real-time Data (.xlsx)", file_types=[".xlsx"])
                process_btn = gr.Button("Align Data", variant="primary")

            with gr.Column():
                status_output = gr.Textbox(label="Status", interactive=False)
                file_output = gr.File(label="Download Aligned Data")

        process_btn.click(
            fn=process_files,
            inputs=[lab_input, rt_input],
            outputs=[file_output, status_output]
        )

    return app

if __name__ == "__main__":
    app = create_ui()
    app.launch()