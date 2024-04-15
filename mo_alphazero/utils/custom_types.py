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
class Checkpoint:
    models: dict[str, dict]
    optimisers: dict[str, dict]


@dataclass
class RolloutResults:
    chkpt: int
    num_samples: float
    eu: float
    neu: float


@dataclass
class VecTrainResults:
    epoch: int
    u0: np.ndarray
    v0: np.ndarray
    loss: float
    value_loss: float
    policy_loss: float
    entropy_loss: float
    grad_norm: float


@dataclass
class ScalarTrainResults:
    epoch: int
    u0: np.ndarray
    loss: float
    value_loss: float
    policy_loss: float
    entropy_loss: float
    grad_norm: float


@dataclass
class DistTrainResults:
    epoch: int
    u0: np.ndarray
    critic_loss: float
    generator_loss: float
    gradient_penalty: float
    policy_loss: float
    entropy_loss: float
    policy_grad_norm: float


@dataclass
class PolicyOutput:
    action: Action
    policy: Policy
    value: np.ndarray


TrainResults = Union[VecTrainResults, DistTrainResults]
Episode = list[Transition]
PolicyFunc = Callable[[State, Vector], PolicyOutput]
