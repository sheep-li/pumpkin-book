import gradio as gr
import tempfile
import os
from soft_sensing.data_processor import align_data

def process_files(lab_file, rt_file):
    if not lab_file or not rt_file:
        return None, "Please upload both laboratory and real-time data files."

    try:
        # Handle Gradio file inputs returning either paths or File objects
        lab_path = lab_file if isinstance(lab_file, str) else getattr(lab_file, 'name', str(lab_file))
        rt_path = rt_file if isinstance(rt_file, str) else getattr(rt_file, 'name', str(rt_file))

        # Create a temporary file for the output
        fd, output_path = tempfile.mkstemp(suffix=".xlsx", prefix="merged_data_")
        os.close(fd)

        # Align data and save to the temporary file
        align_data(lab_path, rt_path, output_path)

        return output_path, "Alignment successful!"
    except Exception as e:
        return None, f"Error during data alignment: {str(e)}"

# Define Gradio interface
with gr.Blocks(title="Soft Sensing Data Alignment") as demo:
    gr.Markdown("# Soft Sensing Data Alignment")
    gr.Markdown("Upload laboratory data and real-time data Excel files to align them based on their timestamps.")

    with gr.Row():
        lab_input = gr.File(label="Laboratory Data (.xlsx)", file_types=[".xlsx"])
        rt_input = gr.File(label="Real-time Data (.xlsx)", file_types=[".xlsx"])

    with gr.Row():
        align_button = gr.Button("Align Data", variant="primary")

    with gr.Row():
        output_file = gr.File(label="Merged Output File", interactive=False)
        status_msg = gr.Textbox(label="Status", interactive=False)

    align_button.click(
        fn=process_files,
        inputs=[lab_input, rt_input],
        outputs=[output_file, status_msg]
    )

if __name__ == "__main__":
    demo.launch()
