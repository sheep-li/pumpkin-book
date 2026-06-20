import pandas as pd
import numpy as np
import argparse
import sys
import gradio as gr
import os

def detect_time_column(df):
    """Attempt to detect the time column in a dataframe."""
    # Check by dtype first
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check by name heuristics
    time_keywords = ['time', 'date', 'timestamp', '时间', '日期']
    for col in df.columns:
        col_lower = str(col).lower()
        if any(keyword in col_lower for keyword in time_keywords):
            # Try parsing it to ensure it's valid
            try:
                pd.to_datetime(df[col].iloc[:10])
                return col
            except Exception:
                pass

    # Check if we can parse any column
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            try:
                pd.to_datetime(df[col].iloc[:10])
                return col
            except Exception:
                pass

    return None

def align_data(lab_file_path, rt_file_path, output_file_path):
    """
    Aligns real-time data to laboratory data using merge_asof backward.
    """
    print(f"Loading files:\n  Lab: {lab_file_path}\n  RT: {rt_file_path}")

    try:
        lab_df = pd.read_excel(lab_file_path)
        rt_df = pd.read_excel(rt_file_path)
    except Exception as e:
        return f"Error reading files: {e}"

    lab_time_col = detect_time_column(lab_df)
    rt_time_col = detect_time_column(rt_df)

    if not lab_time_col:
        return "Could not detect time column in laboratory data."
    if not rt_time_col:
        return "Could not detect time column in real-time data."

    print(f"Detected time columns - Lab: '{lab_time_col}', RT: '{rt_time_col}'")

    # Convert to datetime and drop NaT
    lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
    rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

    lab_df = lab_df.dropna(subset=[lab_time_col])
    rt_df = rt_df.dropna(subset=[rt_time_col])

    # Sort dataframes by time for merge_asof
    lab_df = lab_df.sort_values(by=lab_time_col)
    rt_df = rt_df.sort_values(by=rt_time_col)

    # Track RT columns to drop rows where RT data is entirely missing
    rt_cols = [c for c in rt_df.columns if c != rt_time_col]

    # Align data using backward fill (soft sensing typically predicts current state based on recent past)
    try:
        aligned_df = pd.merge_asof(
            lab_df,
            rt_df,
            left_on=lab_time_col,
            right_on=rt_time_col,
            direction='backward',
            suffixes=('', '_rt')
        )
    except Exception as e:
        return f"Error during alignment (merge_asof): {e}"

    # Resolve merged column names to drop rows with no RT match
    rt_cols_in_merged = [c + '_rt' if c in lab_df.columns and c != lab_time_col else c for c in rt_cols]
    aligned_df = aligned_df.dropna(subset=rt_cols_in_merged, how='all')

    try:
        aligned_df.to_excel(output_file_path, index=False)
        return f"Data successfully aligned and saved to {output_file_path}"
    except Exception as e:
        return f"Error saving output file: {e}"

def gradio_interface(lab_file, rt_file):
    if lab_file is None or rt_file is None:
        return "Please upload both laboratory and real-time data files."

    lab_path = lab_file if isinstance(lab_file, str) else getattr(lab_file, 'name', str(lab_file))
    rt_path = rt_file if isinstance(rt_file, str) else getattr(rt_file, 'name', str(rt_file))

    output_path = "aligned_data.xlsx"

    result = align_data(lab_path, rt_path, output_path)

    if "successfully" in result and os.path.exists(output_path):
        return output_path
    else:
        # We need to return a file, but if it failed, we can't.
        # Gradio File component needs a path or None.
        print(f"Error: {result}")
        return None

def main():
    parser = argparse.ArgumentParser(description="Align laboratory and real-time data for soft sensing.")
    parser.add_argument('lab_data', nargs='?', help="Path to laboratory data Excel file")
    parser.add_argument('rt_data', nargs='?', help="Path to real-time data Excel file")
    parser.add_argument('-o', '--output', default='aligned_output.xlsx', help="Path to save aligned output Excel file")
    parser.add_argument('--ui', action='store_true', help="Launch Gradio web UI")

    args = parser.parse_args()

    if args.ui or (not args.lab_data and not args.rt_data):
        print("Launching Web UI...")
        demo = gr.Interface(
            fn=gradio_interface,
            inputs=[
                gr.File(label="Upload Laboratory Data (化验数据) - .xlsx"),
                gr.File(label="Upload Real-Time Data (实时数据) - .xlsx")
            ],
            outputs=gr.File(label="Download Aligned Data (对齐后数据) - .xlsx"),
            title="Soft Sensing Data Alignment Tool",
            description="Upload lab and real-time data to automatically align them by time."
        )
        demo.launch(server_name="0.0.0.0")
    else:
        if not args.lab_data or not args.rt_data:
            parser.error("Both lab_data and rt_data are required for CLI usage, or run without arguments to start the UI.")

        result = align_data(args.lab_data, args.rt_data, args.output)
        print(result)

if __name__ == "__main__":
    main()
