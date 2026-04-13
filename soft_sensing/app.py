import gradio as gr
import os
from soft_sensing.data_processor import align_data

def process_files(lab_file, rt_file):
    if lab_file is None or rt_file is None:
        return None, "请上传两个文件（化验数据和实时数据）。"

    # Handle Gradio's different file upload return types
    lab_path = lab_file if isinstance(lab_file, str) else getattr(lab_file, 'name', str(lab_file))
    rt_path = rt_file if isinstance(rt_file, str) else getattr(rt_file, 'name', str(rt_file))

    output_path = "aligned_data.xlsx"

    try:
        align_data(lab_path, rt_path, output_path)
        return output_path, f"对齐成功！文件已保存至：{output_path}"
    except Exception as e:
        return None, f"发生错误：{str(e)}"

with gr.Blocks(title="化验数据与实时数据对齐") as demo:
    gr.Markdown("# 化验数据与实时数据对齐工具")
    gr.Markdown("上传化验数据与实时数据的 Excel 文件（.xlsx），程序将自动提取时间戳并进行后向对齐拼接。")

    with gr.Row():
        lab_input = gr.File(label="上传化验数据 (.xlsx)", file_types=[".xlsx"])
        rt_input = gr.File(label="上传实时数据 (.xlsx)", file_types=[".xlsx"])

    btn = gr.Button("开始对齐")

    with gr.Row():
        output_file = gr.File(label="下载对齐后的数据", interactive=False)
        output_msg = gr.Textbox(label="状态信息", interactive=False)

    btn.click(
        fn=process_files,
        inputs=[lab_input, rt_input],
        outputs=[output_file, output_msg]
    )

if __name__ == "__main__":
    demo.launch()
