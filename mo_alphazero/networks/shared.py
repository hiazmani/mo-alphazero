import torch
import numpy as np
import torch.nn as nn

from typing import Callable, Sequence, Optional


def layer_init(layer: nn.Module, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Module:
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


def mlp_block(
        input_dim: int,
        output_dim: int,
        hidden_dims: Sequence[int],
        activation_fn: Callable = nn.ReLU,
        final_layer_std: Optional[float] = None,
        normalisation: Optional[str] = None,
) -> nn.Sequential:
    """Create a block of fully connected layers with specified activations."""
    layers = []
    dims = [input_dim, ] + list(hidden_dims)
    for d_in, d_out in zip(dims[:-1], dims[1:]):
        layers.append(nn.Linear(d_in, d_out))
        if normalisation == 'batch':
            layers.append(nn.BatchNorm1d(d_out))
        elif normalisation == 'layer':
            layers.append(nn.LayerNorm(d_out))
        layers.append(activation_fn())

    layers.append(nn.Linear(dims[-1], output_dim))
    if final_layer_std is not None:
        layer_init(layers[-1], std=final_layer_std)

    return nn.Sequential(*layers)


def preprocess_state(state: torch.Tensor, accrued_reward: torch.Tensor) -> torch.Tensor:
    """Preprocess the state by concatenating the accrued reward."""
    return torch.cat([state, accrued_reward], dim=-1)
