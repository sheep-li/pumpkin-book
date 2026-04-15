import gradio as gr
import pandas as pd
import tempfile
import os
from soft_sensing.data_processor import align_data

def process_files(lab_file, rt_file):
    if lab_file is None or rt_file is None:
        return None

    # Handle Gradio file uploads
    lab_path = lab_file if isinstance(lab_file, str) else getattr(lab_file, 'name', str(lab_file))
    rt_path = rt_file if isinstance(rt_file, str) else getattr(rt_file, 'name', str(rt_file))

    try:
        lab_df = pd.read_excel(lab_path)
        rt_df = pd.read_excel(rt_path)

        aligned_df = align_data(lab_df, rt_df)

        # Save to temporary file to return to user
        fd, temp_path = tempfile.mkstemp(suffix=".xlsx", prefix="aligned_data_")
        os.close(fd)

        aligned_df.to_excel(temp_path, index=False)
        return temp_path
    except Exception as e:
        # For simplicity, returning error message string instead of a file
        raise gr.Error(f"Error processing files: {str(e)}")

with gr.Blocks(title="Soft Sensing Data Alignment") as demo:
    gr.Markdown("# Soft Sensing Data Alignment Tool")
    gr.Markdown("Upload your laboratory and real-time Excel (.xlsx) files below to align them based on time.")

    with gr.Row():
        lab_input = gr.File(label="Laboratory Data (Base, Low Freq) (.xlsx)")
        rt_input = gr.File(label="Real-time Data (High Freq) (.xlsx)")

    align_btn = gr.Button("Align Data")

    output_file = gr.File(label="Aligned Data (.xlsx)")

    align_btn.click(
        fn=process_files,
        inputs=[lab_input, rt_input],
        outputs=[output_file]
    )

if __name__ == "__main__":
    demo.launch()
