import gradio as gr
import pandas as pd
from soft_sensing.data_processor import align_data
import tempfile
import os

def process_files(lab_file, rt_file):
    if not lab_file or not rt_file:
        return None, "Please upload both files."

    try:
        lab_path = lab_file if isinstance(lab_file, str) else getattr(lab_file, 'name', str(lab_file))
        rt_path = rt_file if isinstance(rt_file, str) else getattr(rt_file, 'name', str(rt_file))

        lab_df = pd.read_excel(lab_path)
        rt_df = pd.read_excel(rt_path)

        merged_df = align_data(lab_df, rt_df)

        fd, temp_path = tempfile.mkstemp(suffix=".xlsx")
        os.close(fd)

        merged_df.to_excel(temp_path, index=False)
        return temp_path, "Successfully aligned data!"
    except Exception as e:
        return None, f"Error processing data: {str(e)}"

with gr.Blocks(title="Soft Sensing Data Alignment") as app:
    gr.Markdown("# Soft Sensing Data Alignment")
    gr.Markdown("Upload laboratory and real-time data (.xlsx files) to align them automatically by time.")

    with gr.Row():
        lab_input = gr.File(label="Laboratory Data (.xlsx)", file_types=[".xlsx"])
        rt_input = gr.File(label="Real-time Data (.xlsx)", file_types=[".xlsx"])

    process_btn = gr.Button("Align Data")

    with gr.Row():
        output_file = gr.File(label="Merged Output")
        status_text = gr.Textbox(label="Status")

    process_btn.click(
        fn=process_files,
        inputs=[lab_input, rt_input],
        outputs=[output_file, status_text]
    )

if __name__ == "__main__":
    app.launch(server_name="0.0.0.0")
