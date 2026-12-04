import numpy as np
import pandas as pd


def load_etth1(path="data/ETTh1.csv"):
    """Load ETTh1 and return a (time, 7) float array without the date column."""
    df = pd.read_csv(path)
    df = df.drop(columns=["date"])
    return df.values.astype(np.float32)

HOURS_PER_MONTH = 30 * 24   # 720

def split_and_scale(data, L):
    """Split ETTh1 into train/val/test (12/4/4 months) and normalize with train statistics."""
    m = HOURS_PER_MONTH

    # 1. cut the timeline
    train = data[: 12 * m]
    val = data[12 * m - L : 16 * m]
    test = data[16 * m - L : 20 * m]

    # 2. mean and std per column, from train
    mean = train.mean(axis=0)
    std = train.std(axis=0)

    # 3. apply the same scaling to all three
    return (train - mean) / std, (val - mean) / std, (test - mean) / std