import torch
import numpy as np

from typing import Callable, Union, Optional

from mo_alphazero.utils.custom_types import Vector
from torch.distributions import Categorical


class UtilityFunction:
    """A utility function that maps returns to a utility value."""

    def __init__(self,
                 u_func_np: Callable,
                 u_func_torch: Callable,
                 min_vec: Optional[Vector] = None,
                 max_vec: Optional[Vector] = None,
                 u_func_b_np: Optional[Callable] = None,
                 u_func_b_torch: Optional[Callable] = None,
                 u_config: dict = None,
                 ):
        self.u_func_np = u_func_np
        self.u_func_torch = u_func_torch

        self.u_func_b_np = u_func_b_np if u_func_b_np is not None else u_func_np
        self.u_func_b_torch = u_func_b_torch if u_func_b_torch is not None else u_func_torch

        assert min_vec is not None and max_vec is not None
        self.min_vec = min_vec
        self.max_vec = max_vec
        self.min_u = self(min_vec, normalise=False)
        self.max_u = self(max_vec, normalise=False)

        self.u_name = u_config['u_name']
        self.u_config = u_config

    def __call__(self, vec: Union[np.ndarray, torch.Tensor], normalise: bool = False) -> Union[np.ndarray, torch.Tensor]:
        """Calculate the normalised utility of a vector."""
        if isinstance(vec, np.ndarray):
            utilities = self.u_func_np(vec)
        elif isinstance(vec, torch.Tensor):
            utilities = self.u_func_torch(vec)
        else:
            raise NotImplementedError
        if normalise:
            utilities = self.normalise_utility(utilities)
        return utilities

    def __repr__(self) -> str:
        return f'UtilityFunction({self.u_name})'

    def config(self) -> dict:
        """Return a config dictionary."""
        return {
            **self.u_config,
            "min_vec": self.min_vec.tolist(),
            "max_vec": self.max_vec.tolist(),
        }

    def normalise_utility(self, utilities: Union[np.ndarray, torch.Tensor]) -> Union[np.ndarray, torch.Tensor]:
        """Normalise the utility function."""
        return (utilities - self.min_u) / (self.max_u - self.min_u)

    def from_dist(self,
                  atoms: torch.Tensor,
                  distribution: Categorical,
                  normalise: bool = False
                  ) -> torch.Tensor:
        """Calculate the expected utility from a distribution."""
        return None

    def _array_from_returns(self, returns: np.ndarray) -> np.ndarray:
        """Calculate the expected utility from returns."""
        utilities = self.u_func_b_np(returns)
        return np.mean(utilities, axis=-1)

    def _tensor_from_returns(self, returns: torch.Tensor) -> torch.Tensor:
        """Calculate the expected utility from returns."""
        utilities = self.u_func_b_torch(returns)
        return torch.mean(utilities, dim=-1)

    def from_returns(self,
                     returns: Union[torch.Tensor, np.ndarray],
                     normalise: bool = False
                     ) -> Union[torch.Tensor, np.ndarray]:
        """Calculate the expected utility from returns."""
        if isinstance(returns, np.ndarray):
            utilities = self._array_from_returns(returns)
        elif isinstance(returns, torch.Tensor):
            utilities = self._tensor_from_returns(returns)
        else:
            raise NotImplementedError

        if normalise:
            utilities = self.normalise_utility(utilities)
        return utilities
