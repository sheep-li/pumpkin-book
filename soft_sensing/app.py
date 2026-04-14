import gradio as gr
import pandas as pd
import os
import subprocess
import sys

def process_data(lab_file, rt_file, target_col):
    if lab_file is None or rt_file is None:
        return "Please upload both laboratory and real-time data files.", None

    lab_path = lab_file if isinstance(lab_file, str) else getattr(lab_file, 'name', str(lab_file))
    rt_path = rt_file if isinstance(rt_file, str) else getattr(rt_file, 'name', str(rt_file))

    output_path = "app_results.xlsx"

    cmd = [
        sys.executable, "-m", "soft_sensing.main",
        lab_path, rt_path,
        "-t", target_col,
        "-o", output_path
    ]

    env = os.environ.copy()
    env["PYTHONPATH"] = "."

    try:
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
        log = result.stdout
        if os.path.exists(output_path):
            return log, output_path
        else:
            return log + "\nOutput file was not created.", None
    except subprocess.CalledProcessError as e:
        return f"Error executing pipeline:\n{e.stderr}\n{e.stdout}", None

with gr.Blocks(title="Soft Sensing Pipeline") as demo:
    gr.Markdown("# Soft Sensing Pipeline")
    gr.Markdown("Upload laboratory and real-time data to align, select features, and train SVR, PLS, and LSTM models.")

    with gr.Row():
        lab_input = gr.File(label="Laboratory Data (.xlsx)")
        rt_input = gr.File(label="Real-time Data (.xlsx)")

    target_input = gr.Textbox(label="Target Column Name")

    submit_btn = gr.Button("Run Pipeline")

    with gr.Row():
        log_output = gr.Textbox(label="Logs", lines=10)
        file_output = gr.File(label="Results (.xlsx)")

    submit_btn.click(
        process_data,
        inputs=[lab_input, rt_input, target_input],
        outputs=[log_output, file_output]
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
