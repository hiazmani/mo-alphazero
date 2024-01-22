import torch
import numpy as np
from typing import Callable, Union
from torch.distributions import Categorical


class UtilityFunction:
    """A utility function that maps returns to a utility value."""

    def __init__(self,
                 u_func_np: Callable,
                 u_func_torch: Callable,
                 u_func_b_np: Callable = None,
                 u_func_b_torch: Callable = None,
                 u_func_bb_np: Callable = None,
                 u_func_bb_torch: Callable = None,
                 u_name: str = 'utility function',  # Used for logging.
                 ):
        self.u_func_np = u_func_np
        self.u_func_torch = u_func_torch
        self.u_func_b_np = u_func_b_np if u_func_b_np is not None else u_func_np
        self.u_func_b_torch = u_func_b_torch if u_func_b_torch is not None else u_func_torch
        self.u_func_bb_np = u_func_bb_np if u_func_bb_np is not None else u_func_np
        self.u_func_bb_torch = u_func_bb_torch if u_func_bb_torch is not None else u_func_torch

        self.u_name = u_name

    def __call__(self, vec: np.ndarray):
        """Calculate the utility of a vector.

        Note:
            This squeezes and unsqueezes to not ask for a third variant of the function.
        """
        if isinstance(vec, np.ndarray):
            return self.u_func_np(vec)
        elif isinstance(vec, torch.Tensor):
            return self.u_func_torch(vec)
        else:
            raise NotImplementedError

    def __repr__(self):
        return f'UtilityFunction({self.u_name})'

    def config(self):
        """Return a config dictionary."""
        return {
            "u_name": self.u_name,
        }

    def from_dist(self, atoms: torch.Tensor, distribution: Categorical):
        """Calculate the expected utility from a distribution."""
        return self.u_func(atoms) @ distribution.probs

    def _array_from_returns(self, returns: np.ndarray) -> np.ndarray:
        """Calculate the expected utility from returns."""
        if returns.ndim == 1:
            utilities = self.u_func_np(returns)
        elif returns.ndim == 2:
            utilities = self.u_func_b_np(returns)
        elif returns.ndim == 3:
            utilities = self.u_func_bb_np(returns)
        else:
            raise NotImplementedError
        return np.mean(utilities, axis=-1)

    def _tensor_from_returns(self, returns: torch.Tensor) -> torch.Tensor:
        """Calculate the expected utility from returns."""
        if returns.ndim == 1:
            utilities = self.u_func_torch(returns)
        elif returns.ndim == 2:
            utilities = self.u_func_b_torch(returns)
        elif returns.ndim == 3:
            utilities = self.u_func_bb_torch(returns)
        else:
            raise NotImplementedError
        return torch.mean(utilities, dim=-1)

    def from_returns(self, returns: Union[torch.Tensor, np.ndarray]) -> Union[torch.Tensor, np.ndarray]:
        """Calculate the expected utility from returns."""
        if isinstance(returns, np.ndarray):
            return self._array_from_returns(returns)
        elif isinstance(returns, torch.Tensor):
            return self._tensor_from_returns(returns)
        else:
            raise NotImplementedError
