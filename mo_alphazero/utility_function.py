from typing import Callable
import torch
from torch.distributions import Categorical


class UtilityFunction:
    """A utility function that maps returns to a utility value."""

    def __init__(self,
                 u_func: Callable,
                 u_name: str,  # Used for logging.
                 ):
        self.u_func = u_func
        self.u_name = u_name

    def __call__(self, vec: torch.Tensor):
        """Calculate the utility of a vector."""
        return self.u_func(vec)

    def config(self):
        """Return a config dictionary."""
        return {
            "u_name": self.u_name,
        }

    def from_dist(self, atoms: torch.Tensor, distribution: Categorical):
        """Calculate the expected utility from a distribution."""
        return self.u_func(atoms) @ distribution.probs

    def from_returns(self, returns: torch.Tensor):
        """Calculate the expected utility from returns."""
        return torch.mean(self.u_func(returns))


def make_func(func_name: str):
    """Make a utility function from a specific name."""
    if func_name == 'sum':
        f = UtilityFunction(sum, 'sum')
        return f
    if func_name.startswith('obj'):
        obj = int(func_name.split('_')[1])
        f = UtilityFunction(lambda x: x[obj], f'obj_{obj}')
        return f
    else:
        raise NotImplementedError
