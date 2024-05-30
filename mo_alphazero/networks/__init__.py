import torch.nn as nn

from omegaconf import DictConfig
from mo_alphazero.networks.extended_network import ExtendedNetwork
from mo_alphazero.networks.wgan import WGAN
from typing import Callable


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
        network = ExtendedNetwork(
            obs_dim,
            num_objectives,
            num_actions,
            target=config.target,
            feature_encoder_dims=config.feature_encoder_dims,
            policy_hidden_dims=config.policy_hidden_dims,
            value_hidden_dims=config.value_hidden_dims,
            activation=config.activation,
        )
    elif config.network_type == 'WGAN':
        network = WGAN(
            obs_dim,
            num_objectives,
            critic_hidden_dims=config.critic_hidden_dims,
            generator_hidden_dims=config.generator_hidden_dims,
            critic_activation=config.critic_activation,
            generator_activation=config.generator_activation,
            latent_space=config.latent_space,
        )
    else:
        raise ValueError(f"Network {config.network_type} not supported.")
    return network
