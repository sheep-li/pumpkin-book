import gradio as gr
import os
import tempfile
from soft_sensing.data_processor import align_data

def process_files(lab_file, rt_file):
    if not lab_file or not rt_file:
        return None, "Please upload both laboratory and real-time data files."

    # Handle Gradio file paths robustly (v4.0+)
    lab_path = lab_file if isinstance(lab_file, str) else getattr(lab_file, 'name', str(lab_file))
    rt_path = rt_file if isinstance(rt_file, str) else getattr(rt_file, 'name', str(rt_file))

    try:
        # Create a temporary output file
        fd, output_path = tempfile.mkstemp(suffix=".xlsx", prefix="aligned_data_")
        os.close(fd)

        align_data(lab_path, rt_path, output_path)

        return output_path, f"Successfully aligned data. Download the file below."
    except Exception as e:
        return None, f"Error processing files: {str(e)}"

with gr.Blocks(title="Soft Sensing Data Alignment") as app:
    gr.Markdown("# Soft Sensing Data Alignment")
    gr.Markdown("Upload laboratory data (base with sparse measurements) and real-time data (frequent measurements) to align them automatically by time.")

    with gr.Row():
        lab_input = gr.File(label="Laboratory Data (.xlsx)")
        rt_input = gr.File(label="Real-time Data (.xlsx)")

    align_btn = gr.Button("Align Data", variant="primary")

    with gr.Row():
        status_output = gr.Textbox(label="Status", interactive=False)
        file_output = gr.File(label="Aligned Output Data (.xlsx)")

    align_btn.click(
        fn=process_files,
        inputs=[lab_input, rt_input],
        outputs=[file_output, status_output]
    )

if __name__ == "__main__":
    app.launch()
