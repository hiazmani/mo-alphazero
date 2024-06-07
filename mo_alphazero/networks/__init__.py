import torch.nn as nn

from omegaconf import DictConfig
from mo_alphazero.networks.extended_network import ExtendedNetwork
from mo_alphazero.networks.wgan import WGAN


def init_network(
        obs_dim: tuple[int, ...],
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
            config=config,
        )
    elif config.network_type == 'WGAN':
        network = WGAN(
            obs_dim,
            num_objectives,
            config=config,
        )
    else:
        raise ValueError(f"Network {config.network_type} not supported.")
    return network
