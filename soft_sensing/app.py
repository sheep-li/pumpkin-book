import gradio as gr
from soft_sensing.data_processor import align_data
import tempfile
import os

def process_files(lab_file, rt_file):
    if lab_file is None or rt_file is None:
        return None, "Please upload both laboratory and real-time data files."

    # Handle Gradio file inputs robustly (could be str path or File object)
    lab_path = lab_file if isinstance(lab_file, str) else getattr(lab_file, 'name', str(lab_file))
    rt_path = rt_file if isinstance(rt_file, str) else getattr(rt_file, 'name', str(rt_file))

    try:
        df_merged = align_data(lab_path, rt_path)

        # Create a temporary file for the output
        fd, temp_out_path = tempfile.mkstemp(suffix=".xlsx", prefix="aligned_data_")
        os.close(fd)

        df_merged.to_excel(temp_out_path, index=False)
        return temp_out_path, f"Data successfully aligned! Merged shape: {df_merged.shape}"

    except Exception as e:
        return None, f"Error during alignment: {str(e)}"

# Define Gradio interface
with gr.Blocks(title="Soft Sensing Data Alignment") as app:
    gr.Markdown("# Soft Sensing Data Alignment")
    gr.Markdown("Upload laboratory data (sparse measurements) and real-time data (frequent measurements) to align them by timestamp.")

    with gr.Row():
        with gr.Column():
            lab_input = gr.File(label="Laboratory Data (Excel file)")
            rt_input = gr.File(label="Real-time Data (Excel file)")
            process_btn = gr.Button("Align Data", variant="primary")

        with gr.Column():
            output_msg = gr.Textbox(label="Status message", interactive=False)
            output_file = gr.File(label="Download Aligned Data")

    process_btn.click(
        fn=process_files,
        inputs=[lab_input, rt_input],
        outputs=[output_file, output_msg]
    )

if __name__ == "__main__":
    app.launch()
