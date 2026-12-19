#!/usr/bin/env bash
# Runs the whole project with one command: installs packages, downloads the data
# and runs the notebook from top to bottom.
# Usage (from the repo root): bash scripts/run_all.sh
set -e

# go to the repo root, so the script works from any folder
cd "$(dirname "$0")/.."

# install the exact package versions from uv.lock
uv sync

# download the datasets if they are not already in data/
mkdir -p data
if [ ! -f data/ETTh1.csv ]; then
    curl -L -o data/ETTh1.csv https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv
fi
if [ ! -f data/weather.csv ]; then
    curl -L -o data/weather.csv https://huggingface.co/datasets/AutonLab/Timeseries-PILE/resolve/main/forecasting/autoformer/weather.csv
fi

# run every cell in order and save the outputs in the notebook (about 12 h on CPU)
uv run --with nbconvert jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=-1 \
    --ExecutePreprocessor.kernel_name=python3 \
    notebooks/root_purge_forecasting.ipynb

echo "Done. All results are in notebooks/root_purge_forecasting.ipynb"