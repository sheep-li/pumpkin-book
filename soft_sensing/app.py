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

        aligned_df = align_data(lab_df, rt_df)

        # Create a temporary file to save the output
        fd, temp_path = tempfile.mkstemp(suffix=".xlsx", prefix="aligned_data_")
        os.close(fd)

        aligned_df.to_excel(temp_path, index=False)
        return temp_path, "Data alignment successful!"

    except Exception as e:
        return None, f"Error during data alignment: {e}"

def create_ui():
    with gr.Blocks(title="Soft Sensing Data Alignment") as app:
        gr.Markdown("# Soft Sensing Data Alignment")
        gr.Markdown("Upload laboratory data and real-time data Excel files to align them by timestamp.")

        with gr.Row():
            lab_input = gr.File(label="Laboratory Data (.xlsx)", file_types=[".xlsx", ".xls"])
            rt_input = gr.File(label="Real-time Data (.xlsx)", file_types=[".xlsx", ".xls"])

        align_btn = gr.Button("Align Data", variant="primary")

        status_output = gr.Textbox(label="Status")
        file_output = gr.File(label="Aligned Output Data (.xlsx)")

        align_btn.click(
            fn=process_files,
            inputs=[lab_input, rt_input],
            outputs=[file_output, status_output]
        )

    return app

if __name__ == "__main__":
    app = create_ui()
    app.launch(server_name="0.0.0.0", server_port=7860)
