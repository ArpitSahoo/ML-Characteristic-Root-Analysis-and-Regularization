import numpy as np

def mse(pred, true):
    """Mean Squared Error.
    Args:
        pred: Predicted values.
        true: True values.
    """
    return np.mean((pred - true) ** 2)

def mae(pred, true):
    """Mean Absolute Error.
    Args:
        pred: Predicted values.
        true: True values.
    """
    return np.mean(np.abs(pred - true))