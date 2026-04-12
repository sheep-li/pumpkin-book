import gradio as gr
import os
import tempfile
from soft_sensing.data_processor import align_data

def process_files(lab_file, rt_file):
    if not lab_file or not rt_file:
        return "请上传化验数据和实时数据两个文件。", None

    try:
        # Handle Gradio file inputs (string path or File object)
        lab_path = lab_file if isinstance(lab_file, str) else getattr(lab_file, 'name', str(lab_file))
        rt_path = rt_file if isinstance(rt_file, str) else getattr(rt_file, 'name', str(rt_file))

        # Create a temporary file for the output
        temp_dir = tempfile.gettempdir()
        output_path = os.path.join(temp_dir, "aligned_data.xlsx")

        align_data(lab_path, rt_path, output_path)

        return "数据对齐成功！请下载合并后的文件。", output_path
    except Exception as e:
        return f"处理过程中发生错误: {str(e)}", None

with gr.Blocks(title="软测量数据对齐工具") as app:
    gr.Markdown("# 软测量数据对齐工具")
    gr.Markdown("上传化验数据（稀疏数据）和实时数据（高频数据）的 Excel 文件，程序将自动根据时间戳进行向后对齐（防止未来数据泄露）。")

    with gr.Row():
        lab_input = gr.File(label="上传化验数据 (.xlsx)")
        rt_input = gr.File(label="上传实时数据 (.xlsx)")

    process_btn = gr.Button("开始对齐数据", variant="primary")

    with gr.Row():
        status_output = gr.Textbox(label="状态", interactive=False)
        file_output = gr.File(label="下载合并后的数据")

    process_btn.click(
        fn=process_files,
        inputs=[lab_input, rt_input],
        outputs=[status_output, file_output]
    )

if __name__ == "__main__":
    app.launch()
