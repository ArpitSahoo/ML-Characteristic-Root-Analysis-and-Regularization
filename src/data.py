import numpy as np
import pandas as pd


def load_etth1(path="data/ETTh1.csv"):
    """Load ETTh1 and return a (time, 7) float array without the date column.

    Args:
        path: path to the ETTh1 csv file.

    Return:
        data: array of shape (T, 7), one row per hour, one column per variable.
    """
    df = pd.read_csv(path)
    df = df.drop(columns=["date"])
    return df.values.astype(np.float32)

HOURS_PER_MONTH = 30 * 24   # 720

def split_and_scale(data, L):
    """Split ETTh1 into train/val/test (12/4/4 months) and normalize with train statistics.

    Args:
        data: array of shape (T, 7), the full time series from load_etth1.
        L: lookback, how many past values the model sees (e.g. 720).

    Return:
        train: array of shape (12 months, 7), the normalized train split.
        val: array of shape (L + 4 months, 7), the normalized val split.
        test: array of shape (L + 4 months, 7), the normalized test split.
    """
    m = HOURS_PER_MONTH

    # val and test start L steps early so their first window has a full lookback
    train = data[: 12 * m]
    val = data[12 * m - L : 16 * m]
    test = data[16 * m - L : 20 * m]

    # per-column statistics from train only, so no information leaks from val/test
    mean = train.mean(axis=0)
    std = train.std(axis=0)

    return (train - mean) / std, (val - mean) / std, (test - mean) / std

def make_windows(series, L, H):
    """Cut a time series into sliding windows for training.

    Args:
        series: 2D array of shape (T, C), values in time order, one column per channel.
        L: lookback, how many past values the model sees (e.g. 720).
        H: horizon, how many future values to predict (e.g. 96).

    Returns:
        X: array of shape (N * C, L), the history windows (all channels stacked).
        Y: array of shape (N * C, H), the future windows (all channels stacked).
        N = T - L - H + 1 windows per channel
    """
    X, Y = [], []

    for c in range(series.shape[1]):
        col = series[:, c]
        for i in range(len(col) - L - H + 1):
            X.append(col[i : i + L])
            Y.append(col[i + L : i + L + H])

    return np.array(X), np.array(Y)
