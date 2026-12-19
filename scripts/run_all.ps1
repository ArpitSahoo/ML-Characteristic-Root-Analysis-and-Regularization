# Runs the whole project with one command on Windows (PowerShell): installs packages,
# downloads the data and runs the notebook from top to bottom.
# Usage (from the repo root): powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"   # makes downloads much faster in PowerShell

# go to the repo root, so the script works from any folder
Set-Location (Join-Path $PSScriptRoot "..")

# install the exact package versions from uv.lock
uv sync
if ($LASTEXITCODE -ne 0) { exit 1 }

# download the datasets if they are not already in data/
New-Item -ItemType Directory -Force -Path data | Out-Null
if (-not (Test-Path data\ETTh1.csv)) {
    Invoke-WebRequest -Uri https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv -OutFile data\ETTh1.csv
}
if (-not (Test-Path data\weather.csv)) {
    Invoke-WebRequest -Uri https://huggingface.co/datasets/AutonLab/Timeseries-PILE/resolve/main/forecasting/autoformer/weather.csv -OutFile data\weather.csv
}

# run every cell in order and save the outputs in the notebook (about 12 h on CPU)
uv run --with nbconvert jupyter nbconvert --to notebook --execute --inplace `
    --ExecutePreprocessor.timeout=-1 `
    --ExecutePreprocessor.kernel_name=python3 `
    notebooks/root_purge_forecasting.ipynb
if ($LASTEXITCODE -ne 0) { exit 1 }

Write-Host "Done. All results are in notebooks/root_purge_forecasting.ipynb"