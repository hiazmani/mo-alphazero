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


def make_cobb_douglas(exponents: list[float], eps=1e-3, scale: float = 1.0) -> tuple[Callable, Callable]:
    np_exp = np.array(exponents, dtype=np.float32)
    torch_exp = torch.tensor(exponents, dtype=torch.float32)

    def np_cd(x: np.ndarray) -> np.ndarray:
        return np.prod((x + eps) ** np_exp, axis=-1) * scale

    def torch_cd(x: torch.Tensor) -> torch.Tensor:
        return torch.prod((x + eps) ** torch_exp, dim=-1) * scale

    return np_cd, torch_cd


def make_log_sum(eps: float = 1e-3, scale: float = 1.0) -> tuple[Callable, Callable]:
    """u(x) = scale * sum_i log(x_i + eps)."""
    eps_np = np.float32(eps)
    eps_t  = torch.tensor(eps, dtype=torch.float32)

    def np_log_sum(x: np.ndarray) -> np.ndarray:
        return scale * np.sum(np.log(x + eps_np), axis=-1)

    def torch_log_sum(x: torch.Tensor) -> torch.Tensor:
        return scale * torch.sum(torch.log(x + eps_t), dim=-1)

    return np_log_sum, torch_log_sum
