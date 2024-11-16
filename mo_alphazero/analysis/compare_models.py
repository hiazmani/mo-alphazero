import torch
import torch.nn as nn

from omegaconf import DictConfig, OmegaConf
from torch.utils.data import TensorDataset

from mo_alphazero.networks.generative_model import Trainer, GenModel
from mo_alphazero.networks.wgan import WGAN, WGANTrainer
from mo_alphazero.networks.vae import VAE, VAETrainer
from mo_alphazero.networks.ddpm import DDPM, DDPMTrainer



def eval_model(model: GenModel, trainer: Trainer, dataset: TensorDataset):
    pass


if __name__ == '__main__':
    pass