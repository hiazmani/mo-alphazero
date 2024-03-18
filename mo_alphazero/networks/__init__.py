import torch.nn as nn
from omegaconf import DictConfig
from mo_alphazero.networks.evvn import EVVN
from typing import Callable


def get_activation_fn(activation: str = 'relu') -> Callable:
    """Get the activation function."""
    if activation == 'relu':
        return nn.ReLU
    elif activation == 'tanh':
        return nn.Tanh
    elif activation == 'sigmoid':
        return nn.Sigmoid
    else:
        raise ValueError(f"Activation function {activation} not supported.")


def init_network(obs_dim: int, num_objectives: int, num_actions: int, config: DictConfig) -> nn.Module:
    """Initialise the network.

    Returns:
        nn.Module: The network.
    """
    activation_fn = get_activation_fn(config.activation)

    if config.network_type == 'evvn':
        network = EVVN(obs_dim,
                       num_objectives,
                       num_actions,
                       shared_hidden_dims=config.shared_hidden_dims,
                       policy_hidden_dims=config.policy_hidden_dims,
                       value_hidden_dims=config.value_hidden_dims,
                       activation_fn=activation_fn)
    else:
        raise ValueError(f"Network {config.network} not supported.")
    return network
