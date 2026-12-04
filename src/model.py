import numpy as np
from sklearn.linear_model import LinearRegression


def fit_linear(X, y):
    """Fit a plain linear forecaster with least squares (no bias), using instance normalization.

    Args:
        X: history windows, shape (N, L).
        y: future windows, shape (N, H).

    Returns:
        W: weight matrix, shape (L, H).
    """
    window_mean = X.mean(axis=1, keepdims=True)

    linear_model = LinearRegression(fit_intercept=False)
    linear_model.fit(X - window_mean, y - window_mean)

    W = linear_model.coef_.T
    return W


def predict(X, W):
    """Forecast the next H values for each history window.

    Args:
        X: history windows, shape (N, L).
        W: weight matrix from fit_linear, shape (L, H).

    Returns:
        y_pred: predictions, shape (N, H).
    """
    window_mean = X.mean(axis=1, keepdims=True)

    y_pred = (X - window_mean) @ W + window_mean
    return y_pred