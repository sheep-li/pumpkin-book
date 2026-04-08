import gradio as gr
import os
import tempfile
from soft_sensing.data_processor import align_data

def process_files(lab_file, rt_file):
    if lab_file is None or rt_file is None:
        return None

    # Handle Gradio file input (string or File object)
    lab_path = lab_file if isinstance(lab_file, str) else getattr(lab_file, 'name', str(lab_file))
    rt_path = rt_file if isinstance(rt_file, str) else getattr(rt_file, 'name', str(rt_file))

    # Generate output path
    output_dir = tempfile.mkdtemp()
    output_path = os.path.join(output_dir, "merged_data.xlsx")

    try:
        # Align data
        aligned_file = align_data(lab_path, rt_path, output_path)
        return aligned_file
    except Exception as e:
        print(f"Error during alignment: {e}")
        return None

with gr.Blocks(title="Soft Sensing Data Alignment") as app:
    gr.Markdown("# Soft Sensing Data Alignment")
    gr.Markdown("Upload laboratory data and real-time data to automatically align them by time and generate a merged file.")

    with gr.Row():
        with gr.Column():
            lab_input = gr.File(label="Upload Laboratory Data (.xlsx)")
            rt_input = gr.File(label="Upload Real-time Data (.xlsx)")
            process_btn = gr.Button("Align Data")

        with gr.Column():
            output_file = gr.File(label="Download Merged Data (.xlsx)", interactive=False)

    process_btn.click(
        fn=process_files,
        inputs=[lab_input, rt_input],
        outputs=[output_file]
    )

if __name__ == "__main__":
    app.launch()
