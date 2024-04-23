import numpy as np


def softmax(x: np.ndarray) -> np.ndarray:
    """Compute the softmax of a vector."""
    exp_x = np.exp(x - np.max(x))
    return exp_x / exp_x.sum()
