# CSPM-Net: Parameter-Only Pre-Cycle Quality Prediction

<p align="center">
  <a href="#english"><img src="https://img.shields.io/badge/Language-English-blue?style=for-the-badge" alt="English"></a>
  <a href="#中文"><img src="https://img.shields.io/badge/语言-中文-red?style=for-the-badge" alt="中文"></a>
</p>

---

<details open>
<summary id="english"><strong>English</strong></summary>

## Overview

This repository provides a PyTorch implementation of **CSPM-Net**: **Cross-Modal Stage-Aware Process Memory Network** for parameter-only pre-cycle quality prediction in multiphase batch manufacturing.

The project targets injection-molding quality prediction. It studies how to predict key quality indicators **before production starts**, when the sensor trajectory of the current cycle is still unavailable. During inference, the model only receives the candidate preset process parameters, retrieves similar historical cycles from a process memory bank, and outputs the predicted product quality.

This design is intended for practical manufacturing scenarios such as:

- screening risky parameter settings before machine startup;
- reducing trial molding and material waste;
- supporting process parameter optimization;
- reusing historical sensor trajectories without requiring current-cycle sensor input.

## Key Features and Results

- Supports parameter-only pre-cycle quality prediction for multiphase injection molding.
- Uses real PC and PMMA injection-molding datasets.
- Each material dataset contains 300 molding cycles.
- Each cycle includes 6 process sensor variables, 5 preset process parameters, and two quality indicators: light transmittance and part weight.
- During inference, only the current preset process parameters are required.
- On the PC dataset, CSPM-Net achieved RMSE values of **0.0792** and **0.4212** for transmittance and weight, reducing RMSE by **36.3%** and **22.1%** compared with the strongest sensor-based baseline.
- The same framework was further validated on the PMMA dataset.

## Industrial Motivation

In multiphase batch manufacturing processes such as injection molding, engineers often need to determine whether a candidate parameter setting is safe before the new cycle starts. However, many quality prediction models require current-cycle sensor trajectories, which are only available after production has already begun.

CSPM-Net is designed for the **parameter-only pre-cycle setting**. It stores useful historical process information in a form that can be queried by a new parameter setting, so that quality can be predicted before the current-cycle sensor data are generated.

## Method Overview

CSPM-Net builds a historical process memory bank that can be retrieved by process parameters.

1. **Unsupervised stage segmentation**  
   Historical time-series process data are divided into physically meaningful stages using channel-consistency dynamic programming.

2. **Stage-wise sensor feature extraction**  
   Sensor features are extracted within each stage, and cross-attention is used to align the process parameters with relevant sensor responses.

3. **Quality-sensitive memory construction**  
   Temporal attention selects the stages that are more important to final quality, aggregating multi-stage features into quality-sensitive memory representations.

4. **Parameter-only prediction**  
   When predicting a new parameter setting, the model only receives the current preset parameters, retrieves similar historical cycles from the memory bank, and outputs the predicted quality.

## Dataset and Task Setting

The experiments are based on two real injection-molding datasets collected from PC and PMMA materials.

| Item | Description |
|---|---|
| Materials | PC and PMMA |
| Cycles | 300 molding cycles per material |
| Process sensors | 6 process sensor variables |
| Process parameters | 5 preset process parameters |
| Quality indicators | Light transmittance and part weight |
| Inference input | Current preset process parameters only |
| Current-cycle sensor input during inference | Not used |

Raw data, Excel labels, trained checkpoints, generated plots, and experiment results are intentionally excluded from this repository because they contain private experimental data from the research project.

## Main Results

On the PC dataset, CSPM-Net achieved the following performance:

| Target | RMSE of CSPM-Net | Relative RMSE Reduction |
|---|---:|---:|
| Light transmittance | 0.0792 | 36.3% |
| Part weight | 0.4212 | 22.1% |

The key point is that CSPM-Net achieves these results **without using current-cycle sensor trajectories during inference**. It predicts product quality directly from candidate preset process parameters by retrieving historical process memory.

## Repository Structure

```text
.
├── segmentation.py      # CCDP stage segmentation
├── dataset.py           # Data loading, group split, normalization, datasets
├── model.py             # CSPM-Net encoder and memory decoder
├── utils.py             # Training, validation, metrics, attention extraction
├── hpo.py               # Optuna hyperparameter optimization
├── main.py              # Five-run training/evaluation pipeline
├── cal_error.py         # Result aggregation and visualization
├── run_all.sh           # End-to-end HPO -> train -> plot script
├── requirements.txt
└── README.md
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Expected Data Layout

The code expects the private dataset to be placed locally in a structure like:

```text
csv_data/
├── 1.csv
├── 2.csv
└── ...
PC_merged_output.xlsx
PMMA_merged_output.xlsx
segmentation_breakpoints.csv
```

These files are not included because they contain raw experimental data.

## Usage

### 1. Generate Stage Boundaries

```bash
python segmentation.py \
  --input-dir csv_data \
  --output-path segmentation_breakpoints.csv
```

Default segmentation settings:

- number of stages: `4`
- consistency tolerance: `1.5 s`
- rolling median window: `50` samples

### 2. Hyperparameter Optimization

```bash
python hpo.py \
  --data-dir csv_data \
  --excel-path PC_merged_output.xlsx \
  --seg-path segmentation_breakpoints.csv \
  --target 透光度 \
  --n-trials 50
```

### 3. Train and Evaluate

```bash
python main.py \
  --data-dir csv_data \
  --excel-path PC_merged_output.xlsx \
  --seg-path segmentation_breakpoints.csv \
  --target 透光度 \
  --num-runs 5
```

All five runs are included in the final mean and sample-standard-deviation summary. The code does not run extra candidates and select only the best results.

### 4. Generate Summary Plots

```bash
python cal_error.py \
  --results-dir ./results \
  --target 透光度 \
  --num-runs 5
```

### 5. End-to-End Pipeline

```bash
bash run_all.sh
```

Optional overrides:

```bash
N_TRIALS=30 NUM_RUNS=5 bash run_all.sh 透光度
```

## Reproducibility Notes

- Random seeds are recorded per run in `split_info.json`.
- Normalization and padding statistics are fitted only on training samples.
- Training samples use leave-one-out memory retrieval.
- Validation and test samples retrieve from the full frozen training memory bank.
- Group-isolated train/validation/test splits are used to avoid direct sample leakage and memory-bank leakage.

## Citation

If you use this project, please cite the associated manuscript once available.

## Contact

For questions about this repository, please contact the repository owner through GitHub.

</details>

---

<details>
<summary id="中文"><strong>中文</strong></summary>

## 项目简介

本仓库提供 **CSPM-Net**（Cross-Modal Stage-Aware Process Memory Network）的 PyTorch 实现，用于多阶段批次制造过程中的 **仅参数生产前质量预测**。

项目面向注塑等多阶段批次制造场景，研究在生产开始前、当前周期传感器数据尚未产生时，如何仅凭设定工艺参数提前预测关键质量指标。模型在推理阶段只输入当前候选工艺参数，检索相似历史周期，并输出产品质量预测结果。

该项目主要服务于以下工业制造需求：

- 开机前识别高风险参数；
- 减少试模次数和材料浪费；
- 辅助工艺参数优化；
- 在不使用当前周期传感器数据的情况下复用历史过程经验。

## 主要特点与实验结果

- 支持多阶段注塑过程中的仅参数生产前质量预测。
- 基于 PC/PMMA 两种真实注塑材料数据完成验证。
- 每种材料包含 300 个成型周期。
- 每个周期包含 6 类过程传感器、5 类设定工艺参数，以及透光率/重量双质量指标。
- 推理阶段仅输入当前候选工艺参数，不使用当前周期传感器数据。
- 在 PC 数据集上，透光率/重量 RMSE 分别降至 **0.0792 / 0.4212**，相对最强传感器基线降低 **36.3% / 22.1%**。
- 在 PMMA 数据集上进一步验证了方法的跨材料适用性。

## 工业问题背景

在注塑等多阶段批次制造过程中，工程师往往需要在生产开始前判断一组候选参数是否存在质量风险。但许多质量预测模型依赖当前周期的传感器轨迹，而这些数据只有在生产开始后才能获得。

CSPM-Net 针对的是 **仅参数生产前预测** 场景。它将历史周期中的过程信息存储为可由参数检索的记忆表示，使新参数能够在生产前检索历史过程经验并预测最终质量。

## 方法概览

CSPM-Net 构建了可由参数检索的历史过程记忆库。

1. **无监督阶段划分**  
   先用通道一致性动态规划将历史时序数据划分为物理意义明确的工艺阶段。

2. **阶段内传感器特征提取**  
   提取阶段内传感器特征，并通过交叉注意力让工艺参数对齐相关传感器响应。

3. **质量敏感记忆构建**  
   进一步通过时序注意力筛选对质量更关键的阶段，将多阶段特征聚合为质量敏感记忆表示。

4. **仅参数质量预测**  
   预测新参数时仅输入当前参数，检索相似历史周期并输出质量预测。

## 数据集与任务设置

实验基于 PC 和 PMMA 两种真实注塑材料数据。

| 项目 | 内容 |
|---|---|
| 材料 | PC 和 PMMA |
| 成型周期 | 每种材料 300 个周期 |
| 过程传感器 | 6 类过程传感器 |
| 工艺参数 | 5 类设定工艺参数 |
| 质量指标 | 透光率和重量 |
| 推理输入 | 当前设定工艺参数 |
| 推理阶段当前周期传感器数据 | 不使用 |

由于原始数据涉及实验数据和论文研究数据，原始 CSV、Excel 标签、训练权重、生成图像和完整实验结果未包含在本仓库中。

## 主要结果

在 PC 数据集上，CSPM-Net 达到以下结果：

| 质量指标 | CSPM-Net RMSE | 相对 RMSE 降低 |
|---|---:|---:|
| 透光率 | 0.0792 | 36.3% |
| 重量 | 0.4212 | 22.1% |

关键点在于：CSPM-Net 在推理阶段 **不使用当前周期传感器轨迹**，而是仅凭候选工艺参数检索历史过程记忆并预测产品质量。

## 仓库结构

```text
.
├── segmentation.py      # CCDP 阶段划分
├── dataset.py           # 数据加载、分组划分、归一化、数据集构建
├── model.py             # CSPM-Net 编码器和记忆解码器
├── utils.py             # 训练、验证、评价指标、注意力提取
├── hpo.py               # Optuna 超参数优化
├── main.py              # 五次运行的训练与测试流程
├── cal_error.py         # 结果汇总与可视化
├── run_all.sh           # HPO -> train -> plot 端到端脚本
├── requirements.txt
└── README.md
```

## 安装依赖

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 数据路径要求

代码默认私有数据按如下结构放置在本地：

```text
csv_data/
├── 1.csv
├── 2.csv
└── ...
PC_merged_output.xlsx
PMMA_merged_output.xlsx
segmentation_breakpoints.csv
```

这些文件没有随仓库公开，因为它们包含原始实验数据。

## 使用方法

### 1. 生成阶段边界

```bash
python segmentation.py \
  --input-dir csv_data \
  --output-path segmentation_breakpoints.csv
```

默认阶段划分设置：

- 阶段数：`4`
- 一致性容差：`1.5 s`
- 滚动中值窗口：`50` 个采样点

### 2. 超参数优化

```bash
python hpo.py \
  --data-dir csv_data \
  --excel-path PC_merged_output.xlsx \
  --seg-path segmentation_breakpoints.csv \
  --target 透光度 \
  --n-trials 50
```

### 3. 训练与测试

```bash
python main.py \
  --data-dir csv_data \
  --excel-path PC_merged_output.xlsx \
  --seg-path segmentation_breakpoints.csv \
  --target 透光度 \
  --num-runs 5
```

最终结果会统计全部五次运行的均值和样本标准差，不会额外运行多组实验后只挑选最佳结果。

### 4. 生成结果图

```bash
python cal_error.py \
  --results-dir ./results \
  --target 透光度 \
  --num-runs 5
```

### 5. 端到端流程

```bash
bash run_all.sh
```

可选参数示例：

```bash
N_TRIALS=30 NUM_RUNS=5 bash run_all.sh 透光度
```

## 可复现性说明

- 每次运行的随机种子记录在 `split_info.json` 中。
- 归一化和填充统计量仅基于训练样本拟合。
- 训练样本使用 leave-one-out 记忆检索。
- 验证集和测试集从冻结的完整训练记忆库中检索。
- 采用参数组隔离的训练/验证/测试划分，避免直接样本泄漏和记忆库泄漏。

## 引用

如果你使用本项目，请在论文正式发布后引用对应论文。

## 联系方式

如有问题，可通过 GitHub 联系仓库作者。

</details>
