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


def make_leontief(coefficients: list[float]) -> tuple[Callable, Callable]:
    """Make a Leontief utility function."""
    np_coefficients = np.array(coefficients, dtype=np.float32)
    torch_coefficients = torch.tensor(coefficients, dtype=torch.float32)

    def np_leontief(x: np.ndarray) -> np.ndarray:
        """Leontief utility function."""
        return np.min(x / np_coefficients, axis=-1)

    def torch_leontief(x: torch.Tensor) -> torch.Tensor:
        """Leontief utility function."""
        return torch.min(x / torch_coefficients, dim=-1).values

    return np_leontief, torch_leontief


def make_cobb_douglas(exponents: list[float]) -> tuple[Callable, Callable]:
    """Make a Cobb-Douglas utility function."""
    np_exponents = np.array(exponents, dtype=np.float32)
    torch_exponents = torch.tensor(exponents, dtype=torch.float32)

    def np_cobb_douglas(x: np.ndarray) -> np.ndarray:
        """Cobb-Douglas utility function."""
        return np.prod(x ** np_exponents, axis=-1)

    def torch_cobb_douglas(x: torch.Tensor) -> torch.Tensor:
        """Cobb-Douglas utility function."""
        return torch.prod(x ** torch_exponents, dim=-1)

    return np_cobb_douglas, torch_cobb_douglas
