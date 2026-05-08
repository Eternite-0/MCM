# 数维杯 B 题：智能办公场景下多源异构文件识别与治理优化

本工程用于完成：

1. 问题一：历史真实文件分类与主题归纳；
2. 问题二：新流入数据归类与评价；
3. 问题三：人工复核优先级与资源约束优化。

## 快速开始

```bash
pip install -r requirements.txt
python run_all.py --mode sample --steps all
python run_all.py --mode full --steps all
```

服务器完整数据运行示例：

```bash
export DATASET1_FULL_DIR="/path/to/数据集1：历史真实文件数据"
export DATASET2_FULL_DIR="/path/to/数据集2：后续流入的半结构化记录数据"
export DATASET3_XLSX="/path/to/数据集3：后续流入的匿名原始文件数据.xlsx"
export DATASET4_XLSX="/path/to/数据集4：业务规则与资源约束表.xlsx"
python run_all.py --mode full --steps all --force
```

## 数据放置建议

sample 模式建议把以下附件放到 `project/data/`：

- sample_dataset1.zip
- sample_dataset2.zip
- dataset1_manifest.csv
- dataset1_sample_manifest.csv
- dataset2_manifest.csv
- dataset2_sample_manifest.csv
- 数据集3：后续流入的匿名原始文件数据.xlsx
- 数据集4：业务规则与资源约束表.xlsx

full 模式请修改 `config.py` 中的四个完整数据路径。

## 单独运行

```bash
python run_all.py --mode sample --steps q1
python run_all.py --mode sample --steps q2,q2eval
python run_all.py --mode sample --steps q3
```

## 输出

结果位于 `outputs/`，日志位于 `logs/`，缓存位于 `cache/`。
