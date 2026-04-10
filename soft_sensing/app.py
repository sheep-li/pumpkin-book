import gradio as gr
import pandas as pd
import tempfile
import os
from soft_sensing.data_processor import align_data

def process_files(lab_file, rt_file):
    # Handle Gradio v4.0+ File objects
    lab_path = lab_file if isinstance(lab_file, str) else getattr(lab_file, 'name', str(lab_file))
    rt_path = rt_file if isinstance(rt_file, str) else getattr(rt_file, 'name', str(rt_file))

    try:
        lab_df = pd.read_excel(lab_path)
        rt_df = pd.read_excel(rt_path)

        merged_df = align_data(lab_df, rt_df)

        # Save to temporary file
        fd, output_path = tempfile.mkstemp(suffix=".xlsx", prefix="aligned_data_")
        os.close(fd)

        merged_df.to_excel(output_path, index=False)
        return output_path
    except Exception as e:
        return f"Error: {str(e)}"

def create_app():
    with gr.Blocks(title="Soft Sensing Data Alignment Tool") as app:
        gr.Markdown("# Soft Sensing Data Alignment")
        gr.Markdown("Upload laboratory data and real-time data Excel files. The tool will automatically align the real-time data to the laboratory data timestamps.")

        with gr.Row():
            lab_input = gr.File(label="Laboratory Data (.xlsx)", file_types=[".xlsx"])
            rt_input = gr.File(label="Real-time Data (.xlsx)", file_types=[".xlsx"])

        align_btn = gr.Button("Align Data")

        output_file = gr.File(label="Aligned Output Data (.xlsx)")

        align_btn.click(
            fn=process_files,
            inputs=[lab_input, rt_input],
            outputs=[output_file]
        )

    return app

if __name__ == "__main__":
    app = create_app()
    app.launch()
