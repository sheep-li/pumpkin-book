import gradio as gr
import os
from soft_sensing.pipeline import run_pipeline

def process_files(lab_file, rt_file, target_col):
    # Handle potentially different file input formats in Gradio
    lab_path = lab_file if isinstance(lab_file, str) else getattr(lab_file, 'name', str(lab_file))
    rt_path = rt_file if isinstance(rt_file, str) else getattr(rt_file, 'name', str(rt_file))

    output_path = "results.xlsx"

    try:
        run_pipeline(lab_path, rt_path, target_col, output_path)
        return output_path, f"Successfully generated {output_path}!"
    except Exception as e:
        return None, f"An error occurred: {str(e)}"

def create_app():
    with gr.Blocks() as app:
        gr.Markdown("## Soft Sensing Data Alignment and Modeling")

        with gr.Row():
            with gr.Column():
                lab_input = gr.File(label="Upload Laboratory Data (.xlsx)", file_types=[".xlsx"])
                rt_input = gr.File(label="Upload Real-Time Data (.xlsx)", file_types=[".xlsx"])
                target_input = gr.Textbox(label="Target Column Name", placeholder="e.g., Target_Var")
                submit_btn = gr.Button("Process")

            with gr.Column():
                output_msg = gr.Textbox(label="Status")
                output_file = gr.File(label="Download Results (.xlsx)")

        submit_btn.click(
            fn=process_files,
            inputs=[lab_input, rt_input, target_input],
            outputs=[output_file, output_msg]
        )

    return app

if __name__ == "__main__":
    app = create_app()
    app.launch(server_name="0.0.0.0")
