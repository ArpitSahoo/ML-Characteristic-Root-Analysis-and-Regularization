# Results summary

Reproduction of *Characteristic Root Analysis and Regularization for Linear Time Series Forecasting* (Wang et al., ICLR 2026). Full run with code, outputs and plots: [`root_purge_forecasting.pdf`].

## Setup

- Lookback L = 720, horizons H = 96 and H = 336. All data is normalized with train statistics.
- **ETTh1:** 7 channels, 12/4/4-month train/val/test split, one multivariate W.
- **Weather:** 21 channels, 70/10/20 % split, one W per channel. MSE and MAE are averaged over channels.
- **Models:**
  - **Linear:** closed-form least squares.
  - **RRR:** Linear truncated to rank p. p is chosen on validation from {6, 12, …, H}.
  - **Root Purge:** trained with λ ∈ {0, 0.125, 0.25, 0.5}. λ is chosen on validation MSE.
- Each model was run with 5 seeds (2021 to 2025) and the tables report mean +- std. Linear and RRR are closed form, so their std is 0.

## ETTh1 (test set)

| Model      |   H | MSE           | MAE           | Paper MSE | Δ MSE  | Source |
|------------|----:|---------------|---------------|----------:|-------:|--------|
| Linear     |  96 | 0.375 ± 0.000 | 0.398 ± 0.000 |     0.375 |  0.000 | [output](Images/Etth1%20-%20Linear.png) |
| RRR (p=12) |  96 | 0.367 ± 0.000 | 0.395 ± 0.000 |     0.367 |  0.000 | [output](Images/Etth1%20-%20RRR.png) |
| Root Purge |  96 | 0.366 ± 0.001 | 0.396 ± 0.001 |     0.362 | +0.004 | [output](Images/Etth1%20-%20Root%20Purge.png) |
| Linear     | 336 | 0.439 ± 0.000 | 0.437 ± 0.000 |     0.439 |  0.000 | [output](Images/Etth1%20-%20Linear.png) |
| RRR (p=6)  | 336 | 0.441 ± 0.000 | 0.442 ± 0.000 |     0.430 | +0.011 | [output](Images/Etth1%20-%20RRR.png) |
| Root Purge | 336 | 0.437 ± 0.002 | 0.438 ± 0.002 |     0.432 | +0.005 | [output](Images/Etth1%20-%20Root%20Purge.png) |

Root Purge chose λ = 0.5 for all seeds and both horizons.

## Weather (test set)

| Model      |   H | MSE           | MAE           | Paper MSE | Δ MSE  | Source |
|------------|----:|---------------|---------------|----------:|-------:|--------|
| Linear     |  96 | 0.141 ± 0.000 | 0.191 ± 0.000 |     0.143 | −0.002 | [output](Images/Weather%20-%20Linear.png) |
| RRR (p=6)  |  96 | 0.140 ± 0.000 | 0.190 ± 0.000 |     0.140 |  0.000 | [output](Images/Weather%20-%20RRR.png) |
| Root Purge |  96 | 0.143 ± 0.000 | 0.195 ± 0.000 |     0.142 | +0.001 | [output](Images/Weather%20-%20RootPurge.png) |
| Linear     | 336 | 0.234 ± 0.000 | 0.275 ± 0.000 |     0.237 | −0.003 | [output](Images/Weather%20-%20Linear.png) |
| RRR (p=12) | 336 | 0.232 ± 0.000 | 0.274 ± 0.000 |     0.232 |  0.000 | [output](Images/Weather%20-%20RRR.png) |
| Root Purge | 336 | 0.237 ± 0.001 | 0.279 ± 0.001 |     0.235 | +0.002 | [output](Images/Weather%20-%20RootPurge.png) |

Root Purge chose λ = 0.5 in 3 of 5 seeds at H = 96 and 4 of 5 at H = 336. The other seeds chose λ = 0.25. Paper values come from Table 12 for Linear (gradient-trained, no bias), Table 1 for RRR and Table 13 for Root Purge (time domain).
