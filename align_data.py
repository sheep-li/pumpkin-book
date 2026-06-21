import pandas as pd
import numpy as np
import argparse
import sys
import os
import gradio as gr

def detect_time_column(df):
    """
    Detect the time column in a dataframe.
    """
    common_headers = ['time', 'date', 'timestamp', '时间', '日期']

    # 1. Check if any column is already datetime type
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Check if column names contain common time-related keywords
    for col in df.columns:
        if any(header in str(col).lower() for header in common_headers):
            try:
                # Try parsing the first 10 rows to verify it's a valid datetime
                pd.to_datetime(df[col].head(10))
                return col
            except (ValueError, TypeError):
                continue

    # 3. Try parsing string/object columns as datetime
    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                pd.to_datetime(df[col].head(10))
                return col
            except (ValueError, TypeError):
                continue

    return None

def align_data(lab_path, rt_path, output_path=None):
    """
    Align laboratory data and real-time data.
    """
    try:
        print(f"Reading laboratory data from: {lab_path}")
        lab_df = pd.read_excel(lab_path)
        print(f"Reading real-time data from: {rt_path}")
        rt_df = pd.read_excel(rt_path)
    except Exception as e:
        raise ValueError(f"Error reading Excel files: {e}")

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    if not lab_time_col:
        raise ValueError("Could not detect time column in laboratory data.")
    if not rt_time_col:
        raise ValueError("Could not detect time column in real-time data.")

    print(f"Detected lab time column: {lab_time_col}")
    print(f"Detected real-time time column: {rt_time_col}")

    # Convert to datetime, coercing errors to NaT
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col], errors='coerce')
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col], errors='coerce')

    # Drop rows with NaT in time column and sort
    lab_df = lab_df.dropna(subset=[lab_time_col]).sort_values(by=lab_time_col)
    rt_df = rt_df.dropna(subset=[rt_time_col]).sort_values(by=rt_time_col)

    # Perform alignment using merge_asof
    rt_cols_to_check = [c for c in rt_df.columns if c != rt_time_col]

    # Do merge_asof
    # left_on and right_on are used directly
    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    # Resolve post-merge column names for rt_df columns
    rt_cols_in_merged = [
        c + '_rt' if c in lab_df.columns and c != lab_time_col else c
        for c in rt_cols_to_check
    ]

    # Drop rows where all real-time data is missing (meaning no match was found)
    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    if output_path:
        merged_df.to_excel(output_path, index=False)
        print(f"Aligned data saved to: {output_path}")

    return merged_df

def gradio_align(lab_file, rt_file):
    if lab_file is None or rt_file is None:
        return None, "请上传化验数据和实时数据两个文件。"

    lab_path = lab_file if isinstance(lab_file, str) else getattr(lab_file, 'name', str(lab_file))
    rt_path = rt_file if isinstance(rt_file, str) else getattr(rt_file, 'name', str(rt_file))

    try:
        output_filename = "aligned_output.xlsx"
        align_data(lab_path, rt_path, output_filename)
        return output_filename, f"对齐成功！\n文件已保存为: {output_filename}"
    except Exception as e:
        return None, f"发生错误: {str(e)}"

def run_gradio():
    with gr.Blocks(title="数据对齐工具") as app:
        gr.Markdown("## 软测量任务数据对齐工具")
        gr.Markdown("上传化验数据和实时数据Excel文件。系统将以化验数据的时间为基准，向后寻找最近的实时数据进行对齐。")

        with gr.Row():
            lab_input = gr.File(label="上传化验数据 (Excel)")
            rt_input = gr.File(label="上传实时数据 (Excel)")

        align_btn = gr.Button("开始对齐")

        with gr.Row():
            output_file = gr.File(label="下载对齐后的数据")
            output_msg = gr.Textbox(label="运行状态")

        align_btn.click(
            fn=gradio_align,
            inputs=[lab_input, rt_input],
            outputs=[output_file, output_msg]
        )

    app.launch()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data based on time.")
    parser.add_argument("lab_data", nargs='?', help="Path to the laboratory data Excel file")
    parser.add_argument("rt_data", nargs='?', help="Path to the real-time data Excel file")
    parser.add_argument("-o", "--output", help="Path to save the output aligned Excel file")
    parser.add_argument("--web", action="store_true", help="Launch Gradio web interface")

    args = parser.parse_args()

    if args.web or (not args.lab_data and not args.rt_data):
        print("Starting web interface...")
        run_gradio()
    elif args.lab_data and args.rt_data:
        output_path = args.output if args.output else "output.xlsx"
        align_data(args.lab_data, args.rt_data, output_path)
    else:
        parser.print_help()
        sys.exit(1)
