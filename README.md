# CSPM-Net: Parameter-Only Pre-Cycle Quality Prediction

This repository contains a PyTorch implementation of **CSPM-Net** (Cross-Modal Stage-Aware Process Memory Network), a two-stage model for parameter-only pre-cycle quality prediction in multiphase batch manufacturing.

The project targets injection-molding quality prediction. It uses historical sensor trajectories as a searchable process memory bank, while requiring only preset process parameters at inference time.

## Highlights

- **Channel-consistency dynamic programming segmentation (CCDP)** for stage boundary detection.
- **Stage-wise multimodal encoder** with 1D-CNN sensor encoding, process-parameter-guided cross-attention, and temporal attention.
- **Process memory decoder** that retrieves historical cycle representations using only current process parameters.
- **Leakage-aware memory training** with leave-one-out retrieval for training samples.
- **Group-isolated evaluation** with fixed held-out parameter groups and repeated-run mean/std reporting.
- **Optuna HPO pipeline** for reproducible hyperparameter search.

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

Raw data, Excel labels, trained checkpoints, generated plots, and experiment results are intentionally excluded from the repository.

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

The default segmentation settings follow the manuscript:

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

All five runs are included in the final mean and sample-standard-deviation summary. The code does not run extra candidates and select the best runs.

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

## Method Summary

1. **CCDP segmentation** detects physically meaningful stages from multichannel process signals.
2. **Encoder** converts each historical cycle into a quality-aware memory representation using sensor trajectories, process parameters, and auxiliary quality supervision.
3. **Memory decoder** predicts quality before production by querying the training memory bank using only the candidate process parameters.
4. **Evaluation** uses group-isolated train/validation/test splits to avoid direct sample leakage and memory-bank leakage.

## Notes for Reproducibility

- Random seeds are recorded per run in `split_info.json`.
- Normalization and padding statistics are fitted only on training samples.
- Training samples use leave-one-out memory retrieval.
- Validation and test samples retrieve from the full frozen training memory bank.

## Citation

If you use this project, please cite the associated manuscript once available.
