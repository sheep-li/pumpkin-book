import gradio as gr
import subprocess
import os

def process_data(lab_file, rt_file):
    output_file = "output.xlsx"

    # Run the main.py script
    cmd = [
        "python", "-m", "soft_sensing.main",
        lab_file.name,
        rt_file.name,
        "-o", output_file
    ]

    try:
        env = os.environ.copy()
        env["PYTHONPATH"] = "."
        result = subprocess.run(cmd, capture_output=True, text=True, check=True, env=env)
        log = result.stdout
        if os.path.exists(output_file):
            return output_file, log
        else:
            return None, "Error: Output file not generated.\n\n" + log
    except subprocess.CalledProcessError as e:
        return None, f"Error running pipeline: {e}\n\nStdout:\n{e.stdout}\n\nStderr:\n{e.stderr}"

with gr.Blocks(title="Soft Sensing Pipeline") as demo:
    gr.Markdown("# Soft Sensing Data Alignment and Modeling Pipeline")

    with gr.Row():
        lab_input = gr.File(label="Laboratory Data (.xlsx)", file_types=[".xlsx"])
        rt_input = gr.File(label="Real-time Data (.xlsx)", file_types=[".xlsx"])

    process_btn = gr.Button("Run Pipeline")

    with gr.Row():
        output_file = gr.File(label="Output Results (.xlsx)")
        output_log = gr.Textbox(label="Logs", lines=10)

    process_btn.click(
        fn=process_data,
        inputs=[lab_input, rt_input],
        outputs=[output_file, output_log]
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0")
