import gradio as gr
import pandas as pd
import os
from soft_sensing.data_processor import align_data

def process_files(lab_file, rt_file):
    if lab_file is None or rt_file is None:
        return "Please upload both files.", None

    try:
        lab_path = lab_file if isinstance(lab_file, str) else getattr(lab_file, 'name', str(lab_file))
        rt_path = rt_file if isinstance(rt_file, str) else getattr(rt_file, 'name', str(rt_file))

        lab_df = pd.read_excel(lab_path)
        rt_df = pd.read_excel(rt_path)

        merged_df = align_data(lab_df, rt_df)

        output_path = "aligned_data.xlsx"
        merged_df.to_excel(output_path, index=False)

        return "Alignment successful!", output_path
    except Exception as e:
        return f"Error occurred: {str(e)}", None

with gr.Blocks(title="Soft Sensing Data Alignment") as demo:
    gr.Markdown("# Soft Sensing Data Alignment")
    gr.Markdown("Upload laboratory data and real-time data to align them based on their time stamps.")

    with gr.Row():
        lab_input = gr.File(label="Laboratory Data (.xlsx)")
        rt_input = gr.File(label="Real-time Data (.xlsx)")

    align_btn = gr.Button("Align Data")

    status_output = gr.Textbox(label="Status")
    file_output = gr.File(label="Download Aligned Data")

    align_btn.click(
        fn=process_files,
        inputs=[lab_input, rt_input],
        outputs=[status_output, file_output]
    )

if __name__ == "__main__":
    demo.launch()
