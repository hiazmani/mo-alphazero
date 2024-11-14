import numpy as np
import torch

from omegaconf import DictConfig
from dataclasses import dataclass
from typing import TypeAlias, Union, Callable, Optional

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


@dataclass(kw_only=True)
class ScalarTrainResults:
    epoch: int
    v0: np.ndarray
    loss: float
    policy_loss: float
    value_loss: float
    ranked_reward_loss: float
    entropy_loss: float
    grad_norm: float


@dataclass(kw_only=True)
class VecTrainResults(ScalarTrainResults):
    u0: np.ndarray


@dataclass(kw_only=True)
class DistTrainResults(ScalarTrainResults):
    critic_loss: float
    generator_loss: float
    gradient_penalty: float


@dataclass
class SimpleCriticTrainResults:
    loss: float
    grad_norm: float


@dataclass
class WGANTrainResults:
    critic_loss: float
    generator_loss: float
    gradient_penalty: float
    generator_grad_norm: float
    critic_grad_norm: float


@dataclass
class DDPMTrainResults:
    loss: float
    grad_norm: float


@dataclass
class VAETrainResults:
    loss: float
    kl_loss: float
    reconstruction_loss: float
    grad_norm: float


@dataclass
class PolicyOutput:
    action: Action
    policy: Policy
    value: np.ndarray


@dataclass
class SelectionOutput:
    action: Action
    reward: Vector
    next_state: State
    done: bool
    should_expand: bool
    info: dict


@dataclass
class WorkerInput:
    config: DictConfig
    exp_id: str
    model_checkpoint: int
    job_type: str


TrainResults: TypeAlias = Union[VecTrainResults, DistTrainResults]
Episode: TypeAlias = list[Transition]
PolicyFunc: TypeAlias = Callable[[State, Vector, np.ndarray], PolicyOutput]
