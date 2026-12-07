import numpy as np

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