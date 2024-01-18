import torch
import numpy as np
from typing import Callable, Tuple, Union


def sum_func_torch(batch: torch.Tensor) -> torch.Tensor:
    """Return the sum of each vector in the batch."""
    return batch.sum(dim=-1)


def sum_func_np(batch: np.ndarray) -> np.ndarray:
    """Return the sum of each vector in the batch."""
    return batch.sum(axis=-1)


def make_obj(obj: int) -> Tuple[Callable, Callable, Callable]:
    """Return a function that returns the obj-th element of a vector."""

    def f(batch: Union[torch.Tensor, np.ndarray]) -> Union[torch.Tensor, np.ndarray]:
        return batch[obj]

    def f_b(batch: Union[torch.Tensor, np.ndarray]) -> Union[torch.Tensor, np.ndarray]:
        return batch[:, obj]

    def f_bb(batch: Union[torch.Tensor, np.ndarray]) -> Union[torch.Tensor, np.ndarray]:
        return batch[:, :, obj]

    return f, f_b, f_bb
