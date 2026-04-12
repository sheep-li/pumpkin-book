import argparse
import sys
from soft_sensing.data_processor import align_data

def main():
    parser = argparse.ArgumentParser(description="软测量数据对齐工具")
    parser.add_argument("lab_data_file", help="化验数据文件路径 (.xlsx)")
    parser.add_argument("rt_data_file", help="实时数据文件路径 (.xlsx)")
    parser.add_argument("-o", "--output", default="merged_data.xlsx", help="输出文件路径 (.xlsx)，默认：merged_data.xlsx")
    parser.add_argument("-t", "--target_col", help="目标变量列名（选填，用于后续分析）")

    args = parser.parse_args()

    print(f"正在读取文件...")
    print(f"化验数据: {args.lab_data_file}")
    print(f"实时数据: {args.rt_data_file}")

    try:
        output_file = align_data(args.lab_data_file, args.rt_data_file, args.output)
        print(f"\n对齐成功！结果已保存至: {output_file}")

        if args.target_col:
            print(f"提示：您已指定目标变量列名为 '{args.target_col}'。后续可用于特征选择或模型训练。")
    except Exception as e:
        print(f"\n处理过程中发生错误: {str(e)}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
