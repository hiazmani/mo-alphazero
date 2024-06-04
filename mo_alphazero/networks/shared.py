import torch
import numpy as np
import torch.nn as nn

from typing import Callable, Sequence, Optional


def load_activation(activation: str) -> Callable:
    if activation == 'relu':
        return nn.ReLU
    elif activation == 'gelu':
        return nn.GELU
    elif activation == 'tanh':
        return nn.Tanh
    elif activation == 'identity':
        return nn.Identity
    else:
        raise ValueError(f'Activation {activation} is not supported.')


def layer_init(layer: nn.Module, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Module:
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


def mlp_block(
        input_dim: int,
        output_dim: int,
        hidden_dims: Sequence[int],
        activation: str = 'relu',
        final_layer_std: Optional[float] = None,
        normalisation: Optional[str] = None,
) -> nn.Sequential:
    """Create a block of fully connected layers with specified activations."""
    layers = []
    dims = [input_dim, ] + list(hidden_dims)
    activation_fn = load_activation(activation)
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


def conv2d_block(
        input_dim: int,
        output_dim: int,
        hidden_dims: Sequence[int],
        activation_fn: Callable = nn.ReLU,
        normalisation: Optional[str] = None,
) -> nn.Sequential:
    """Create a block of 2D convolutional layers with specified activations."""
    layers = []
    dims = [input_dim, ] + list(hidden_dims)
    for d_in, d_out in zip(dims[:-1], dims[1:]):
        layers.append(nn.Conv2d(d_in, d_out, kernel_size=3, stride=1, padding=1))
        if normalisation == 'batch':
            layers.append(nn.BatchNorm2d(d_out))
        elif normalisation == 'layer':
            layers.append(nn.LayerNorm(d_out))
        layers.append(activation_fn())

    layers.append(nn.Flatten())  # Consider the output of the convolutional layers as a feature vector.
    layers.append(nn.Linear(dims[-1], output_dim))  # Apply a final linear layer to get the output dimension.
    return nn.Sequential(*layers)


def preprocess_state(state: torch.Tensor, accrued_reward: torch.Tensor) -> torch.Tensor:
    """Preprocess the state by concatenating the accrued reward."""
    state_shape = accrued_reward.shape[:-1] + (-1,)
    return torch.cat([state.view(state_shape), accrued_reward], dim=-1)
