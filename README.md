# Characteristic Root Analysis and Regularization for Linear Time Series Forecasting

Portfolio project for IDATG2208 Introduction to Machine Learning (NTNU, project 7)

We reproduce *Characteristic Root Analysis and Regularization for Linear Time Series
Forecasting* (Wang et al., ICLR 2026, [arXiv:2509.23597](https://arxiv.org/abs/2509.23597)).
A plain linear forecaster, Reduced-Rank Regression (RRR) and Root Purge are compared on
ETTh1 and Weather, and Root Purge is compared with Ridge regression, early stopping,
a 1D CNN and an ensemble of the linear model and the CNN.

## Requirements

- [uv](https://docs.astral.sh/uv/)
- Python 3.12 (uv installs it if it is missing)

## Run everything

From the repository root:

Mac, Linux, or Windows with Git Bash/WSL:
```
bash scripts/run_all.sh
```

Windows PowerShell:
```
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
```

The script:
1. installs the exact package versions from `uv.lock` (`uv sync`),
2. downloads ETTh1 and Weather into `data/` if they are missing,
3. runs `notebooks/root_purge_forecasting.ipynb` from top to bottom and saves all outputs in it.

All random parts use the fixed seeds 2021–2025. A full run takes about 12 hours on a CPU
(AMD Ryzen 7 9800X3D, 32 GB RAM, no GPU). The compute report per experiment is in the report.

To run the notebook by hand instead: `uv sync`, open the notebook, select the `.venv`
kernel and run all cells.

## Data

| Dataset | Source |
|---|---|
| ETTh1 | [ETDataset](https://github.com/zhouhaoyi/ETDataset) |
| Weather | [Autoformer](https://github.com/thuml/Autoformer) |

The data is not tracked by git. `run_all.sh` downloads it.

## Structure

```
notebooks/
  root_purge_forecasting.ipynb   all experiments (tasks E, D, C, B and A)
src/
  data.py         loading, train/val/test split, scaling and sliding windows
  model.py        plain linear model, RRR and Root Purge
  model_book.py   Ridge regression and early stopping
  cnn.py          1D CNN
  analysis.py     characteristic roots and prediction-interval coverage
  robustness.py   noise and helper functions for the robustness sweeps
  metrics.py      MSE and MAE
scripts/
  run_all.sh      one-command run
```

## Credits

`fit_root_purge` in `src/model.py` is inspired by the official implementation
([Wangzzzzzzzz/RootPurge](https://github.com/Wangzzzzzzzz/RootPurge)), with changes
for this project.
