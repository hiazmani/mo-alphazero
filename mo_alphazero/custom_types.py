from dataclasses import dataclass
import numpy as np
from typing import TypeVar

Env = TypeVar("Env")
State = TypeVar("State")
Action = TypeVar("Action")
TreeNode = TypeVar("TreeNode")  # Necessary since Python does not allow type annotations with the enclosing type.


@dataclass
class Transition:
    """A transition from the environment."""
    state: State
    action: Action
    next_state: State
    reward: np.ndarray
    done: bool


@dataclass
class Sample:
    """A sample from the replay buffer."""
    state: State
    policy: np.ndarray
    value: np.ndarray
