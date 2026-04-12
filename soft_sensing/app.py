import gradio as gr
import pandas as pd
from soft_sensing.data_processor import align_data
import os

def process_files(lab_file, rt_file):
    if lab_file is None or rt_file is None:
        return "Please upload both lab and real-time data files."

    lab_path = lab_file if isinstance(lab_file, str) else getattr(lab_file, 'name', str(lab_file))
    rt_path = rt_file if isinstance(rt_file, str) else getattr(rt_file, 'name', str(rt_file))

    try:
        lab_df = pd.read_excel(lab_path)
        rt_df = pd.read_excel(rt_path)

        merged_df = align_data(lab_df, rt_df)

        output_path = "merged_data.xlsx"
        merged_df.to_excel(output_path, index=False)

        return output_path

    except Exception as e:
        return str(e)

iface = gr.Interface(
    fn=process_files,
    inputs=[
        gr.File(label="Lab Data Excel File"),
        gr.File(label="Real-Time Data Excel File")
    ],
    outputs=gr.File(label="Merged Data Excel File"),
    title="Soft Sensing Data Alignment",
    description="Upload lab data and real-time data to align them based on time."
)

if __name__ == "__main__":
    iface.launch()
