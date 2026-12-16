import numpy as np
import torch
from sklearn.linear_model import Ridge

def fit_ridge(X, y, alpha):
    """Ridge forecaster, book ch. 4, no bias, with instance normalization.

    Args:
        X: history windows, shape (N, L)
        y: future windows, shape (N, H)
        alpha: regularization strength

    Returns:
        W: weight matrix, shape (L, H)
    """
    window_mean = X.mean(axis=1, keepdims=True)

    ridge_model = Ridge(alpha=alpha, fit_intercept=False, solver="cholesky")
    ridge_model.fit(X - window_mean, y - window_mean)

    W = ridge_model.coef_.T
    return W