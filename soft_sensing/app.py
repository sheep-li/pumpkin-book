import streamlit as st
import pandas as pd
import io

st.set_page_config(page_title="数据对齐工具", layout="wide")

st.title("软测量化验与实时数据对齐工具")
st.write("上传两个 Excel (.xlsx) 文件，选择对应的时间戳列，程序将自动提取共同时间戳并拼接变量数据，生成新的文件供下载。")

col1, col2 = st.columns(2)

with col1:
    st.subheader("文件 1 (例如：化验数据)")
    file1 = st.file_uploader("上传文件 1", type=["xlsx", "xls"], key="file1")

with col2:
    st.subheader("文件 2 (例如：实时数据)")
    file2 = st.file_uploader("上传文件 2", type=["xlsx", "xls"], key="file2")

if file1 and file2:
    try:
        df1 = pd.read_excel(file1)
        df2 = pd.read_excel(file2)

        col1_sel, col2_sel = st.columns(2)

        with col1_sel:
            # 尝试自动寻找包含时间的列，或者默认第一列
            time_col_options_1 = df1.columns.tolist()
            default_index_1 = 0
            for i, col in enumerate(time_col_options_1):
                if '时间' in str(col) or 'time' in str(col).lower() or 'date' in str(col).lower():
                    default_index_1 = i
                    break
            time_col1 = st.selectbox("选择文件 1 的时间戳列", time_col_options_1, index=default_index_1, key="time_col1")

        with col2_sel:
            time_col_options_2 = df2.columns.tolist()
            default_index_2 = 0
            for i, col in enumerate(time_col_options_2):
                if '时间' in str(col) or 'time' in str(col).lower() or 'date' in str(col).lower():
                    default_index_2 = i
                    break
            time_col2 = st.selectbox("选择文件 2 的时间戳列", time_col_options_2, index=default_index_2, key="time_col2")

        if st.button("开始对齐数据", type="primary"):
            with st.spinner("正在对齐数据..."):
                # 转换时间列格式以确保可以匹配
                df1[time_col1] = pd.to_datetime(df1[time_col1])
                df2[time_col2] = pd.to_datetime(df2[time_col2])

                # 我们使用 inner join 来提取共同时间戳
                merged_df = pd.merge(df1, df2, left_on=time_col1, right_on=time_col2, how='inner', suffixes=('_file1', '_file2'))

                # 如果两个时间戳列名不同，保留第一个并重命名，删除第二个
                if time_col1 != time_col2:
                    merged_df = merged_df.drop(columns=[time_col2])
                    merged_df = merged_df.rename(columns={time_col1: '对齐时间戳'})
                else:
                    merged_df = merged_df.rename(columns={time_col1: '对齐时间戳'})

                st.success(f"数据对齐成功！共提取到 {len(merged_df)} 条共同时间戳记录。")

                st.dataframe(merged_df.head())

                # 将合并后的 dataframe 转换为 excel
                output = io.BytesIO()
                with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
                    merged_df.to_excel(writer, index=False, sheet_name='Aligned_Data')

                processed_data = output.getvalue()

                st.download_button(
                    label="下载对齐后的数据 (Excel)",
                    data=processed_data,
                    file_name="aligned_data.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )
    except Exception as e:
        st.error(f"处理文件时出错: {e}")
