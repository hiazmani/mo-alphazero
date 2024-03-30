import torch
import torch.nn as nn

from omegaconf import DictConfig
from mo_alphazero.networks.extended_network import ExtendedNetwork
from mo_alphazero.networks.wgan import WGAN
from typing import Callable


def get_activation_fn(activation: str = 'relu') -> Callable:
    """Get the activation function."""
    if activation == 'relu':
        return nn.ReLU
    elif activation == 'tanh':
        return nn.Tanh
    elif activation == 'sigmoid':
        return nn.Sigmoid
    elif activation == 'gelu':
        return nn.GELU
    else:
        raise ValueError(f"Activation function {activation} not supported.")


def init_network(
        obs_dim: int,
        num_objectives: int,
        num_actions: int,
        config: DictConfig
) -> nn.Module:
    """Initialise the network.

    Returns:
        nn.Module: The network.
    """
    if config.network_type == 'extended_network':
        activation_fn = get_activation_fn(config.activation)
        network = ExtendedNetwork(
            obs_dim,
            num_objectives,
            num_actions,
            predict_vector=config.predict_vector,
            shared_hidden_dims=config.shared_hidden_dims,
            policy_hidden_dims=config.policy_hidden_dims,
            value_hidden_dims=config.value_hidden_dims,
            activation_fn=activation_fn
        )
    elif config.network_type == 'WGAN':
        network = WGAN(
            obs_dim,
            num_objectives,
            num_actions,
            critic_hidden_dims=config.critic_hidden_dims,
            generator_hidden_dims=config.generator_hidden_dims,
            policy_hidden_dims=config.policy_hidden_dims,
            critic_activation_fn=get_activation_fn(config.critic_activation),
            generator_activation_fn=get_activation_fn(config.generator_activation),
            policy_activation_fn=get_activation_fn(config.policy_activation),
            latent_space=config.latent_space,
        )
    else:
        raise ValueError(f"Network {config.network_type} not supported.")
    return network
