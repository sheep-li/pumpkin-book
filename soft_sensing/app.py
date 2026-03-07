import streamlit as st
import pandas as pd
import io

st.set_page_config(page_title="化验数据与实时数据对齐程序", layout="wide")

st.title("化验数据与实时数据对齐程序 (软测量任务)")
st.write("上传化验数据和实时数据（Excel格式），程序将自动提取共同时间戳并进行数据拼接。")

col1, col2 = st.columns(2)

with col1:
    lab_file = st.file_uploader("上传化验数据文件 (.xlsx)", type=["xlsx"])
with col2:
    rt_file = st.file_uploader("上传实时数据文件 (.xlsx)", type=["xlsx"])

if lab_file and rt_file:
    try:
        lab_df = pd.read_excel(lab_file)
        rt_df = pd.read_excel(rt_file)

        st.subheader("数据预览")
        col3, col4 = st.columns(2)
        with col3:
            st.write("化验数据预览：")
            st.dataframe(lab_df.head())
        with col4:
            st.write("实时数据预览：")
            st.dataframe(rt_df.head())

        st.subheader("对齐设置")
        col5, col6 = st.columns(2)
        with col5:
            lab_time_col = st.selectbox("请选择化验数据的时间戳列", lab_df.columns, index=0)
        with col6:
            rt_time_col = st.selectbox("请选择实时数据的时间戳列", rt_df.columns, index=0)

        if st.button("执行对齐拼接", type="primary"):
            with st.spinner('正在处理数据...'):
                lab_df[lab_time_col] = pd.to_datetime(lab_df[lab_time_col])
                rt_df[rt_time_col] = pd.to_datetime(rt_df[rt_time_col])

                # 基于时间戳列内部拼接（提取共同时间戳）
                merged_df = pd.merge(lab_df, rt_df, left_on=lab_time_col, right_on=rt_time_col, how='inner')

                if len(merged_df) == 0:
                    st.warning("未找到共同的时间戳，对齐后的数据为空，请检查时间戳格式是否一致。")
                else:
                    st.success(f"对齐成功！共匹配到 {len(merged_df)} 条数据。")
                    st.write("对齐结果预览：")
                    st.dataframe(merged_df.head())

                    # 导出为excel
                    output = io.BytesIO()
                    with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
                        merged_df.to_excel(writer, index=False)

                    st.download_button(
                        label="⬇️ 下载对齐后的数据文件 (.xlsx)",
                        data=output.getvalue(),
                        file_name="aligned_data.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    )
    except Exception as e:
        st.error(f"处理数据时发生错误：{e}")
