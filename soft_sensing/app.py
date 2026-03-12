import gradio as gr
import pandas as pd
import tempfile
import os

def find_time_column(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    time_keywords = ['time', 'date', '时间', 'timestamp']
    for col in df.columns:
        col_lower = str(col).lower()
        for kw in time_keywords:
            if kw in col_lower:
                return col
    return None

def align_data_ui(lab_file, rt_file):
    if not lab_file or not rt_file:
        return None, "请上传化验数据和实时数据文件。"

    try:
        lab_df = pd.read_excel(lab_file.name)
        rt_df = pd.read_excel(rt_file.name)

        lab_time_col = find_time_column(lab_df)
        rt_time_col = find_time_column(rt_df)

        if not lab_time_col:
            return None, "化验数据中未找到时间列。"
        if not rt_time_col:
            return None, "实时数据中未找到时间列。"

        lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
        rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

        lab_df = lab_df.sort_values(by=lab_time_col).dropna(subset=[lab_time_col])
        rt_df = rt_df.sort_values(by=rt_time_col).dropna(subset=[rt_time_col])

        lab_df = lab_df.rename(columns={lab_time_col: 'Aligned_Time'})
        rt_df = rt_df.rename(columns={rt_time_col: 'Aligned_Time'})

        merged_df = pd.merge_asof(lab_df, rt_df, on='Aligned_Time', direction='nearest')

        temp_dir = tempfile.mkdtemp()
        output_path = os.path.join(temp_dir, "aligned_data.xlsx")
        merged_df.to_excel(output_path, index=False)

        return output_path, "对齐成功！请下载文件。"
    except Exception as e:
        return None, f"发生错误: {str(e)}"

with gr.Blocks(title="软测量数据对齐工具") as app:
    gr.Markdown("# 软测量数据对齐工具")
    gr.Markdown("上传化验数据和实时数据，程序会自动提取共同时间戳，将变量拼接对齐。")

    with gr.Row():
        lab_input = gr.File(label="上传化验数据 (.xlsx)")
        rt_input = gr.File(label="上传实时数据 (.xlsx)")

    btn = gr.Button("开始对齐")

    with gr.Row():
        file_output = gr.File(label="下载对齐后的文件")
        msg_output = gr.Textbox(label="状态信息")

    btn.click(fn=align_data_ui, inputs=[lab_input, rt_input], outputs=[file_output, msg_output])

if __name__ == "__main__":
    app.launch()
