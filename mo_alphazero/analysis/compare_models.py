import torch
import torch.nn as nn

from omegaconf import DictConfig, OmegaConf
from torch.utils.data import TensorDataset

from mo_alphazero.networks.trainer import Trainer
from mo_alphazero.networks.wgan import WGAN, WGANTrainer
from mo_alphazero.networks.vae import VAE, VAETrainer
from mo_alphazero.networks.ddpm import GaussianDiffusion, DiffusionTrainer


# Note: Should these metrics be aggreggated over augmented states?
def mean_kolmogorov_smirnov_distance():
    pass


def mean_correlation_similarity():
    pass


def eval_model(model: nn.Module, trainer: Trainer, dataset: TensorDataset):
    trainer.train(dataset)
    states, accrued_rewards = dataset.tensors
    generated_data = model.sample(states, accrued_rewards)
    return generated_data


if __name__ == '__main__':
    pass