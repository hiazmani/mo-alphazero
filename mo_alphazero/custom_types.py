import numpy as np
import torch
from dataclasses import dataclass
from typing import TypeAlias, Union

State: TypeAlias = np.ndarray
Action: TypeAlias = Union[np.ndarray, int]
Vector: TypeAlias = np.ndarray
Policy: TypeAlias = np.ndarray
TensorState: TypeAlias = torch.Tensor
TensorPolicy: TypeAlias = torch.Tensor
TensorVector: TypeAlias = torch.Tensor


@dataclass
class Sample:
    """A sample from the replay buffer."""
    state: State
    value: Vector
    policy: Policy
