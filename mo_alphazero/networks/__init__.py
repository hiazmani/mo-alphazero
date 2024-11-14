import torch.nn as nn

from omegaconf import DictConfig
from mo_alphazero.networks.generative_model import Trainer
from mo_alphazero.networks.wgan import WGAN, WGANTrainer
from mo_alphazero.networks.ddpm import DDPM, DDPMTrainer
from mo_alphazero.networks.vae import VAE, VAETrainer
from mo_alphazero.networks.simple_critic import SimpleCritic, SimpleCriticTrainer
from mo_alphazero.networks.policy import Policy


def init_network(
        obs_dim: tuple[int, ...],
        num_objectives: int,
        num_actions: int,
        config: DictConfig
) -> Policy | SimpleCritic | WGAN | DDPM | VAE:
    """Initialise the network.

    Returns:
        nn.Module: The network.
    """
    if config.network_type == 'policy':
        network = Policy(
            obs_dim,
            num_objectives,
            num_actions,
            config=config,
        )
    elif config.network_type == 'simple':
        network = SimpleCritic(
            obs_dim,
            num_objectives,
            config=config,
        )
    elif config.network_type == 'WGAN':
        network = WGAN(
            obs_dim,
            num_objectives,
            config=config,
        )
    elif config.network_type == 'DDPM':
        network = DDPM(
            obs_dim,
            num_objectives,
            config=config,
        )
    elif config.network_type == 'VAE':
        network = VAE(
            obs_dim,
            num_objectives,
            config=config,
        )
    else:
        raise ValueError(f"Network {config.network_type} not supported.")
    return network


def init_trainer(
        network: SimpleCritic | WGAN | DDPM | VAE,
        config: DictConfig,
) -> Trainer:
    """Initialise the trainer.

    Returns:
        nn.Module: The trainer.
    """
    if config.network_type == 'policy':
        raise ValueError("Policy networks do not require a trainer.")
    elif config.network_type == 'simple':
        trainer = SimpleCriticTrainer(
            network,
            **config.training,
        )
    elif config.network_type == 'WGAN':
        trainer = WGANTrainer(
            network,
            **config.training,
        )
    elif config.network_type == 'DDPM':
        trainer = DDPMTrainer(
            network,
            **config.training,
        )
    elif config.network_type == 'VAE':
        trainer = VAETrainer(
            network,
            **config.training,
        )
    else:
        raise ValueError(f"Network {config.network_type} not supported.")
    return trainer
