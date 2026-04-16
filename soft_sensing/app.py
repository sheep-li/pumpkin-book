import gradio as gr
import pandas as pd
import tempfile
import os
from soft_sensing.data_processor import align_data

def process_files(lab_file, rt_file):
    if lab_file is None or rt_file is None:
        return None, "Please upload both laboratory and real-time data files."

    # Handle Gradio v4.0+ file objects
    lab_path = lab_file if isinstance(lab_file, str) else getattr(lab_file, 'name', str(lab_file))
    rt_path = rt_file if isinstance(rt_file, str) else getattr(rt_file, 'name', str(rt_file))

    try:
        lab_df = pd.read_excel(lab_path)
        rt_df = pd.read_excel(rt_path)
    except Exception as e:
        return None, f"Error reading Excel files: {str(e)}"

    try:
        merged_df = align_data(lab_df, rt_df)
    except Exception as e:
        return None, f"Error aligning data: {str(e)}"

    try:
        # Save to a temporary file
        fd, temp_path = tempfile.mkstemp(suffix=".xlsx")
        os.close(fd)
        merged_df.to_excel(temp_path, index=False)
        return temp_path, "Data successfully aligned and merged!"
    except Exception as e:
        return None, f"Error saving merged data: {str(e)}"

def create_ui():
    with gr.Blocks(title="Soft Sensing Data Alignment") as demo:
        gr.Markdown("# Soft Sensing Data Alignment")
        gr.Markdown("Upload laboratory data and real-time data Excel files to align them based on their time columns.")

        with gr.Row():
            lab_file_input = gr.File(label="Laboratory Data (.xlsx)")
            rt_file_input = gr.File(label="Real-time Data (.xlsx)")

        process_btn = gr.Button("Align Data")

        with gr.Row():
            output_file = gr.File(label="Aligned Output Data (.xlsx)", interactive=False)
            status_text = gr.Textbox(label="Status", interactive=False)

        process_btn.click(
            fn=process_files,
            inputs=[lab_file_input, rt_file_input],
            outputs=[output_file, status_text]
        )

    return demo

if __name__ == "__main__":
    app = create_ui()
    app.launch()
