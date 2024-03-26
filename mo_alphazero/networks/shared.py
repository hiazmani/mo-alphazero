import torch
import numpy as np
import torch.nn as nn

from typing import Callable, Sequence


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


def mlp_block(hidden_dims: Sequence[int], activation_fn: Callable = nn.ReLU) -> nn.Sequential:
    """Create a block of fully connected layers with ReLU activations."""
    layers = []
    for hidden_in, hidden_out in zip(hidden_dims[:-1], hidden_dims[1:]):
        layers.extend([
            layer_init(nn.Linear(hidden_in, hidden_out)),
            activation_fn()
        ])
    return nn.Sequential(*layers)


def preprocess_state(state: torch.Tensor, accrued_reward: torch.Tensor) -> torch.Tensor:
    """Preprocess the state by concatenating the accrued reward."""
    return torch.cat([state, accrued_reward], dim=-1)
