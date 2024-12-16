import random
import torch
import numpy as np

from typing import Sequence

from mo_alphazero.utils.custom_types import Vector, RolloutResults
from mo_alphazero.utility.utility_function import UtilityFunction


def softmax(x: np.ndarray) -> np.ndarray:
    """Compute the softmax of a vector."""
    exp_x = np.exp(x - np.max(x))
    return exp_x / exp_x.sum()


def calc_results(total_returns: Sequence[Vector], u_func: UtilityFunction, checkpoint: int) -> RolloutResults:
    """Construct the results of a batch of rollouts."""
    total_returns = np.array(total_returns)
    eu = u_func.from_returns(total_returns)
    neu = u_func.normalise_utility(eu)
    results = RolloutResults(
        chkpt=checkpoint,
        num_samples=len(total_returns),
        eu=float(eu),
        neu=float(neu)
    )
    return results


def seed_everything(seed: int):
    """Seed all random number generators."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
