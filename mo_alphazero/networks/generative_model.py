import torch
import torch.nn as nn
from torch.utils.data import TensorDataset
from abc import ABC, abstractmethod

from typing import Optional
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset

from mo_alphazero.networks.shared import mlp_block
from mo_alphazero.networks.state_encoder import StateEncoder
from mo_alphazero.utils.custom_types import VAETrainResults
from mo_alphazero.utils.functions import global_grad_norm


class Trainer:
    def train(self, data: TensorDataset):
        raise NotImplementedError


class GenModel(nn.Module):
    def __init__(
            self,
            obs_dim: tuple[int, ...],
            num_objectives: int,
    ):
        super(GenModel, self).__init__()
        self.obs_dim = obs_dim
        self.num_objectives = num_objectives

    def _add_sample_dim(
            self,
            x: torch.Tensor,
            num_samples: Optional[int] = None
    ) -> tuple[torch.Tensor, int, tuple[int, ...]]:
        if num_samples is None:
            total_samples = x.shape[0]
            final_shape = x.shape
        else:
            num_inputs = x.shape[0]
            x = torch.broadcast_to(x, (num_samples,) + x.shape)
            final_shape = x.shape
            total_samples = num_inputs * num_samples
            x = x.view(total_samples, *x.shape[-1])

        final_shape = final_shape[:-1] + (self.num_objectives,)
        return x, total_samples, final_shape

    def sample(
            self,
            state: torch.Tensor,
            accrued_reward: torch.Tensor,
            weight: Optional[torch.Tensor] = None,
            num_samples: Optional[int] = None,
    ) -> torch.Tensor:
        raise NotImplementedError
