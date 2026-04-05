import gradio as gr
import pandas as pd
import tempfile
import os
from soft_sensing.data_processor import align_data

def process_files(lab_file, rt_file):
    if not lab_file or not rt_file:
        return None, "Please upload both files."

    try:
        lab_df = pd.read_excel(lab_file.name)
        rt_df = pd.read_excel(rt_file.name)

        merged_df = align_data(lab_df, rt_df)

        # Create a temporary file to save the output
        fd, path = tempfile.mkstemp(suffix=".xlsx")
        os.close(fd)

        merged_df.to_excel(path, index=False)
        return path, "Alignment successful!"
    except Exception as e:
        return None, f"Error during alignment: {str(e)}"

# Create the Gradio interface
with gr.Blocks(title="Soft Sensing Data Alignment") as demo:
    gr.Markdown("# Soft Sensing Data Alignment")
    gr.Markdown("Upload laboratory data and real-time data Excel files to align them based on timestamps.")

    with gr.Row():
        lab_input = gr.File(label="Laboratory Data (.xlsx)", file_types=[".xlsx"])
        rt_input = gr.File(label="Real-time Data (.xlsx)", file_types=[".xlsx"])

    align_button = gr.Button("Align Data")

    with gr.Row():
        output_file = gr.File(label="Aligned Output Data (.xlsx)")
        status_text = gr.Textbox(label="Status", interactive=False)

    align_button.click(
        fn=process_files,
        inputs=[lab_input, rt_input],
        outputs=[output_file, status_text]
    )

if __name__ == "__main__":
    demo.launch()
