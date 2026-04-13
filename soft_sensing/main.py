import argparse
import sys
from soft_sensing.data_processor import align_data

def main():
    parser = argparse.ArgumentParser(description="化验数据与实时数据对齐工具 (Soft Sensing Data Alignment)")
    parser.add_argument("lab_file", help="化验数据文件路径 (.xlsx)")
    parser.add_argument("rt_file", help="实时数据文件路径 (.xlsx)")
    parser.add_argument("-o", "--output", default="aligned_data.xlsx", help="输出文件路径 (默认: aligned_data.xlsx)")
    parser.add_argument("-t", "--target", help="目标列名 (可选，当前主要用于兼容后续扩展)")

    args = parser.parse_args()

    try:
        print(f"正在对齐数据...\n化验数据: {args.lab_file}\n实时数据: {args.rt_file}")
        output_path = align_data(args.lab_file, args.rt_file, args.output)
        print(f"对齐成功！结果已保存至: {output_path}")
    except Exception as e:
        print(f"错误: {str(e)}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
