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

def output_directions(X, W):
    """Directions of the fitted forecasts, strongest first (steps 2-3 of Algorithm 1).

    Args:
        X: history windows, shape (N, L).
        W: least squares weights from fit_linear, shape (L, H).

    Returns:
        Vt: shape (H, H), row i is the i-th strongest output direction.
    """
    window_mean = X.mean(axis=1, keepdims=True)

    # fitted values in the same normalized space that fit_linear was trained in
    y_pred = (X - window_mean) @ W

    # SVD of the fitted values (not of W), full_matrices=False avoids an N x N matrix
    _, _, Vt = np.linalg.svd(y_pred, full_matrices=False)
    return Vt


def reduce_rank(W, Vt, p):
    """Keep only the top p output directions of W (step 4 of Algorithm 1).

    Args:
        W: least squares weights, shape (L, H).
        Vt: output directions from output_directions, shape (H, H).
        p: rank to keep, 1 <= p <= H.

    Returns:
        W_rrr: weight matrix of rank p, shape (L, H).
    """
    V_rank = Vt[:p].T  # (H, p)
    return W @ V_rank @ V_rank.T


def fit_rrr(X, y, p):
    """Fit a Reduced-Rank Regression forecaster (Algorithm 1 in the paper).

    Args:
        X: history windows, shape (N, L).
        y: future windows, shape (N, H).
        p: rank to keep, 1 <= p <= H.

    Returns:
        W: weight matrix of rank p, shape (L, H).
    """
    W = fit_linear(X, y)
    Vt = output_directions(X, W)
    return reduce_rank(W, Vt, p)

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