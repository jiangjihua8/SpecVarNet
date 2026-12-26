# SpecVarNet

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official PyTorch implementation of **"SpecVarNet: Pre-Cycle Spectral Demodulation and Cycle-Anchored Variate Attention for Multivariate Time Series Forecasting"**.

## Overview

SpecVarNet is a dual-stream framework for multivariate time series forecasting across both low-dimensional quasi-periodic series (`C = 7`) and high-dimensional spatially coupled grids (`C = 137-862`). It pairs a **Pre-Cycle Spectral Demodulator (`PCSD`)**, which aligns cross-variate complex modes across three frequency bands *before* continuous periodic subtraction, with **Cycle-Anchored Variate Attention (`CAVA`)**, which applies single-layer inverted self-attention on cycle-stripped residuals and re-injects future periodic anchors via factorized channel and phase embeddings. Both streams are combined through a state-adaptive convex gate regularized by stochastic branch drop.

<p align="center">
  <img src="assets/radar.png" width="46%" alt="Overall average rank across eight benchmarks">
</p>

## Overall Architecture

<p align="center">
  <img src="assets/overview.png" width="95%" alt="SpecVarNet overall architecture">
</p>

## Main Results

Across **8 public benchmarks** (`L = 96`, `H in {96, 192, 336, 720}`), SpecVarNet achieves strong overall forecasting accuracy and consistent cross-scale generalization across both low-dimensional quasi-periodic series and high-dimensional sensor grids.

<p align="center">
  <img src="assets/main_results_ett.png" width="98%" alt="Main results on ETT benchmarks">
</p>

<p align="center">
  <img src="assets/main_results_other.png" width="98%" alt="Main results on Weather, Solar, Electricity, and Traffic">
</p>

## Analysis & Visualization

**Ablation and statistical rank.** Nemenyi critical difference diagram across 8 benchmarks and 13 control variants across causal ablation, spectral ordering, width-matched replacement, and placebo settings:

<p align="center">
  <img src="assets/cd_ablation.png" width="95%" alt="Nemenyi CD diagram and ablation study">
</p>

**Qualitative comparison.** Forecast trajectories on an illustrative Electricity test window (`L = 96 -> H = 96`):

<p align="center">
  <img src="assets/waveforms.png" width="90%" alt="Forecast visualization on Electricity">
</p>

## Getting Started

### 1. Installation

```bash
conda create -n specvarnet python=3.10 -y
conda activate specvarnet
pip install -r requirements.txt
```

### 2. Data Preparation

Download the preprocessed benchmarks from [Time-Series-Library](https://github.com/thuml/Time-Series-Library) or [iTransformer](https://github.com/thuml/iTransformer) and organize them under `./dataset/`:

```text
dataset/
├── ETT-small/    # ETTh1.csv, ETTh2.csv, ETTm1.csv, ETTm2.csv
├── weather/      # weather.csv
├── solar/        # solar_AL.txt
├── electricity/  # electricity.csv
└── traffic/      # traffic.csv
```

### 3. Training & Evaluation

Run the scripts under `./scripts/` to reproduce all four horizons (`96, 192, 336, 720`):

```bash
bash ./scripts/ETTh1.sh
bash ./scripts/ETTh2.sh
bash ./scripts/ETTm1.sh
bash ./scripts/ETTm2.sh
bash ./scripts/weather.sh
bash ./scripts/solar.sh
bash ./scripts/electricity.sh
bash ./scripts/traffic.sh
```

Checkpoints and evaluation arrays (`metrics.npy`, `pred.npy`, `true.npy`) are written to `./checkpoints/` and `./results/`.

## Citation

If you find SpecVarNet useful for your research, please consider citing:

```bibtex
@article{jiang2026specvarnet,
  title={SpecVarNet: Pre-Cycle Spectral Demodulation and Cycle-Anchored Variate Attention for Multivariate Time Series Forecasting},
  author={Jiang, Jihua and Wang, Yong},
  journal={Manuscript submitted for publication},
  year={2026}
}
```

## Acknowledgement

We appreciate the following open-source repositories for datasets and baseline implementations:
- [Time-Series-Library](https://github.com/thuml/Time-Series-Library)
- [iTransformer](https://github.com/thuml/iTransformer)
- [CycleNet](https://github.com/ACAT-SCUT/CycleNet)
- [Paloma](https://github.com/TSTS13/Paloma)
- [EMAformer](https://github.com/PlanckChang/EMAformer)
