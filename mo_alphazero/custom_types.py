import numpy as np
import torch
from dataclasses import dataclass
from typing import TypeAlias, Union

State: TypeAlias = np.ndarray
Action: TypeAlias = Union[np.ndarray, int]
Vector: TypeAlias = np.ndarray
Policy: TypeAlias = np.ndarray


@dataclass
class Sample:
    """A sample from the replay buffer."""
    state: State
    value: Vector
    policy: Policy


@dataclass
class Transition:
    """A transition from the environment."""
    state: State
    reward: Vector
    mcts_value: Vector
    policy: Policy
    terminated: bool
    truncated: bool
