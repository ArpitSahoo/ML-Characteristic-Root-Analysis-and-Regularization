# ML-Characteristic-Root-Analysis-and-Regularization

Written by: Bjorn Ivar and Arpit Sahoo

Portfolio project for IDATG2208 (project 7). We reproduce *Characteristic Root Analysis and Regularization for Linear Time Series Forecasting* (Wang et al., ICLR 2026, [arXiv:2509.23597](https://arxiv.org/abs/2509.23597)), comparing a plain linear forecaster, Reduced-Rank Regression and Root Purge on the ETTh1 and Weather datasets.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```
uv sync
```

## Data

Download `ETTh1.csv` and `weather.csv` (linked from the [Autoformer repository](https://github.com/thuml/Autoformer)) and put them in a `data/` folder. The data is not tracked by git.

## Structure

- `notebooks/`: experiments
- `src/`: Python code
