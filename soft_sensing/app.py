import gradio as gr
import os
from data_processor import process_and_align_files

def handle_alignment(lab_file, rt_file):
    # In Gradio v4, file inputs might be strings (paths) or file objects
    lab_path = lab_file if isinstance(lab_file, str) else getattr(lab_file, 'name', str(lab_file))
    rt_path = rt_file if isinstance(rt_file, str) else getattr(rt_file, 'name', str(rt_file))

    if not lab_path or not rt_path:
        return None, "Please upload both the laboratory data and real-time data files."

    output_path = "aligned_data.xlsx"

    try:
        process_and_align_files(lab_path, rt_path, output_path)
        return output_path, "Data alignment successful! Download the file below."
    except Exception as e:
        return None, f"An error occurred during alignment: {str(e)}"

with gr.Blocks(title="Soft Sensing Data Alignment") as demo:
    gr.Markdown("# 软测量化验数据与实时数据对齐程序")
    gr.Markdown("上传化验数据（稀疏目标）和实时数据（高频特征）的 Excel 文件。程序将自动提取共同时间戳进行拼接对齐，并生成新的 Excel 文件。")

    with gr.Row():
        lab_input = gr.File(label="化验数据 (Laboratory Data .xlsx)", file_types=[".xlsx"])
        rt_input = gr.File(label="实时数据 (Real-Time Data .xlsx)", file_types=[".xlsx"])

    align_btn = gr.Button("开始对齐 (Align Data)")

    status_output = gr.Textbox(label="状态 (Status)", interactive=False)
    file_output = gr.File(label="对齐后数据 (Aligned Data Output)")

    align_btn.click(
        fn=handle_alignment,
        inputs=[lab_input, rt_input],
        outputs=[file_output, status_output]
    )

if __name__ == "__main__":
    demo.launch()
