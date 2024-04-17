import torch
import numpy as np
from typing import Callable


def make_dot_product(coefficients: list[float]) -> tuple[Callable, Callable]:
    """Make a dot product utility function."""
    np_coefficients = np.array(coefficients, dtype=np.float32)
    torch_coefficients = torch.tensor(coefficients, dtype=torch.float32)

    def np_dot_product(x: np.ndarray) -> np.ndarray:
        """Dot product utility function."""
        return np.dot(x, np_coefficients)

    def torch_dot_product(x: torch.Tensor) -> torch.Tensor:
        """Dot product utility function."""
        return torch.einsum('bi, i -> b', x, torch_coefficients)

    return np_dot_product, torch_dot_product
