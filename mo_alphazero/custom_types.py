import numpy as np
import torch
from dataclasses import dataclass
from typing import TypeAlias, Union, Callable

State: TypeAlias = np.ndarray
Action: TypeAlias = Union[np.ndarray, int]
Vector: TypeAlias = np.ndarray
Policy: TypeAlias = np.ndarray


@dataclass
class Sample:
    """A sample from the replay buffer."""
    state: State
    accrued_reward: Vector
    value: Vector
    policy: Policy


@dataclass
class Transition:
    """A transition from the environment."""
    state: State
    accrued_reward: Vector
    reward: Vector
    value: Vector
    policy: Policy
    terminated: bool
    truncated: bool


@dataclass
class RolloutResults:
    num_samples: float
    eu: float
    neu: float


TrainResults = dict[str, float]
Episode = list[Transition]
PolicyFunc = Callable[[State, Vector], tuple[Policy, Vector]]
