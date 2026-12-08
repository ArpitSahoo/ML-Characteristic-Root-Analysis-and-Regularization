import numpy as np
from src.data import make_windows
from src.model import predict

def characteristic_roots(W, head=0):
    """Characteristic roots of one column of a linear weight matrix.

    Args:
        W: weight matrix, shape (L, H).
        head: which column of W to use.

    Returns:
        roots: complex array with L + head roots.
    """
    L = W.shape[0]

    W_eff = W + (1 - W.sum(axis=0, keepdims=True)) / L
    w = W_eff[:, head]

    root = np.roots(np.concatenate([[1.0], np.zeros(head), -w[::-1]]))
    return root

def interval_coverage(W, val, test, H, alpha=0.2):
    """Compute the coverage of a prediction interval for a linear model.

    Args:
        W: weight matrix, shape (L, H).
        val: validation data, shape (N_val, D).
        test: test data, shape (N_test, D).
        H: prediction horizon.
    Returns:
        coverage: fraction of test points inside the prediction interval.
    """
    X_val, y_val   = make_windows(val, L=W.shape[0], H=H)
    X_test, y_test = make_windows(test, L=W.shape[0], H=H)

    R = y_val - predict(X_val, W)
    q_lo = np.quantile(R, alpha/2, axis=0)
    q_hi = np.quantile(R, 1 - alpha/2, axis=0)
    y_pred = predict(X_test, W)
    lower, upper = y_pred + q_lo, y_pred + q_hi
    inside = (y_test >= lower) & (y_test <= upper)
    return inside.mean(), (upper - lower).mean(), inside.mean(axis=0)