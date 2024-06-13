import torch
import numpy as np

from typing import Callable, Optional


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


def make_leontief(
        coefficients: list[float],
        offset: Optional[list[float]] = None,
        scale: float = 1.
) -> tuple[Callable, Callable]:
    np_coefficients = np.array(coefficients, dtype=np.float32)
    torch_coefficients = torch.tensor(coefficients, dtype=torch.float32)

    if offset is None:
        np_offset = np.zeros(len(coefficients), dtype=np.float32)
        torch_offset = torch.zeros(len(coefficients), dtype=torch.float32)
    else:
        np_offset = np.array(offset, dtype=np.float32)
        torch_offset = torch.tensor(offset, dtype=torch.float32)

    def np_offset_scaled_leontief(x: np.ndarray) -> np.ndarray:
        x = np_offset + x
        return np.min(x / np_coefficients, axis=-1) * scale

    def torch_offset_scaled_leontief(x: torch.Tensor) -> torch.Tensor:
        x = torch_offset + x
        return torch.min(x / torch_coefficients, dim=-1).values * scale

    return np_offset_scaled_leontief, torch_offset_scaled_leontief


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
