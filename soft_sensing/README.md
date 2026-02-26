# 软测量数据对齐工具

该工具用于将化验数据（低频）与实时过程数据（高频）按照时间戳进行对齐拼接。

## 功能

1. 读取两个Excel文件：
    - 化验数据文件（Lab Data）：通常包含稀疏的化验指标。
    - 实时数据文件（Real-time Data）：包含密集的传感器数据。
2. 自动识别时间戳列（支持包含 'time', 'date', 'ts' 等关键词的列名，否则默认为第一列）。
3. 使用 `merge_asof` 方法，将实时数据对齐到化验数据的时间点（寻找最近的记录）。
4. 输出合并后的 Excel 文件。

## 使用方法

### 1. 安装依赖

确保已安装 Python 环境，并安装所需库：

```bash
pip install pandas openpyxl
```

### 2. 运行脚本

使用命令行运行脚本：

```bash
python soft_sensing/align_data.py <化验数据文件路径> <实时数据文件路径> [选项]
```

**参数说明：**

- `lab_file`: 化验数据 Excel 文件路径。
- `realtime_file`: 实时数据 Excel 文件路径。
- `--output`, `-o`: 输出文件路径（默认为 `aligned_data.xlsx`）。
- `--tolerance`, `-t`: 时间容差（分钟），默认 15 分钟。如果在容差范围内找不到实时数据，则填充为空值。

**示例：**

```bash
python soft_sensing/align_data.py data/lab_results.xlsx data/dcs_data.xlsx -o result.xlsx -t 10
```

## 测试

可以使用提供的测试脚本生成模拟数据并进行验证：

1. 生成模拟数据：
   ```bash
   python soft_sensing/generate_mock_data.py
   ```
   这将生成 `soft_sensing/lab_data.xlsx` 和 `soft_sensing/realtime_data.xlsx`。

2. 运行对齐：
   ```bash
   python soft_sensing/align_data.py soft_sensing/lab_data.xlsx soft_sensing/realtime_data.xlsx -o soft_sensing/aligned_result.xlsx
   ```

3. 查看结果：
   打开 `soft_sensing/aligned_result.xlsx` 确认数据已正确合并。
