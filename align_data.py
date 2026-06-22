import argparse
import pandas as pd
import gradio as gr
import warnings

warnings.filterwarnings('ignore')

def detect_time_column(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    common_names = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        if any(name in str(col).lower() for name in common_names):
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except:
                pass

    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            try:
                # Try parsing first 10 rows
                pd.to_datetime(df[col].head(10))
                df[col] = pd.to_datetime(df[col])
                return col
            except:
                pass
    return None

def align_data(lab_path, rt_path, output_path=None):
    lab_path_str = lab_path if isinstance(lab_path, str) else getattr(lab_path, 'name', str(lab_path))
    rt_path_str = rt_path if isinstance(rt_path, str) else getattr(rt_path, 'name', str(rt_path))

    lab_df = pd.read_excel(lab_path_str)
    rt_df = pd.read_excel(rt_path_str)

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    if not lab_time_col or not rt_time_col:
        raise ValueError("Could not detect time columns in the data files.")

    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    rt_cols_to_check = [col for col in rt_df.columns if col != rt_time_col]

    merged_df = pd.merge_asof(
        lab_df,
        rt_df,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='backward',
        suffixes=('', '_rt')
    )

    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols_to_check]

    merged_df = merged_df.dropna(subset=rt_cols_in_merged, how='all')

    merged_df = merged_df.ffill().bfill()

    if output_path is None:
        output_path = "aligned_data.xlsx"

    merged_df.to_excel(output_path, index=False)
    return output_path

def create_gradio_app():
    with gr.Blocks(title="数据对齐工具") as app:
        gr.Markdown("## 软测量任务化验数据与实时数据对齐工具")
        gr.Markdown("请上传包含化验数据和实时数据的 Excel (.xlsx) 文件。")

        with gr.Row():
            lab_file = gr.File(label="化验数据文件 (Excel)")
            rt_file = gr.File(label="实时数据文件 (Excel)")

        align_btn = gr.Button("对齐数据并生成文件", variant="primary")

        output_file = gr.File(label="对齐后生成的文件")

        align_btn.click(
            fn=align_data,
            inputs=[lab_file, rt_file],
            outputs=output_file
        )
    return app

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data for soft sensing tasks.")
    parser.add_argument("lab_data", nargs="?", help="Path to the laboratory data Excel file")
    parser.add_argument("rt_data", nargs="?", help="Path to the real-time data Excel file")
    parser.add_argument("-o", "--output", default="aligned_data.xlsx", help="Path for the output Excel file")
    parser.add_argument("--web", action="store_true", help="Launch the Gradio web interface")

    args = parser.parse_args()

    if args.web or (not args.lab_data and not args.rt_data):
        app = create_gradio_app()
        app.launch()
    elif args.lab_data and args.rt_data:
        print(f"Aligning {args.lab_data} with {args.rt_data}...")
        try:
            output = align_data(args.lab_data, args.rt_data, args.output)
            print(f"Successfully aligned data and saved to {output}")
        except Exception as e:
            print(f"Error during data alignment: {e}")
    else:
        print("Please provide both lab and real-time data files or use --web to launch the web interface.")
        parser.print_help()
