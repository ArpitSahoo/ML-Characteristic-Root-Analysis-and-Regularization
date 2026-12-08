#!/usr/bin/env bash
# Downloads the datasets used in this project into data/.
# Usage (from the repo root): bash scripts/download_data.sh
set -e

mkdir -p data
curl -L -o data/ETTh1.csv https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv

curl -L -o data/weather.csv https://huggingface.co/datasets/AutonLab/Timeseries-PILE/resolve/main/forecasting/autoformer/weather.csv