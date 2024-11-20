import torch
import torch.nn as nn

from typing import Optional
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset

from mo_alphazero.networks.generative_model import Trainer
from mo_alphazero.networks.shared import mlp_block
from mo_alphazero.networks.state_encoder import StateEncoder
from mo_alphazero.utils.custom_types import SimpleCriticTrainResults
from mo_alphazero.utils.functions import global_grad_norm


class SimpleCritic(nn.Module):
    """A simple critic network."""

    def __init__(
            self,
            obs_dim: tuple[int, ...],
            num_objectives: int,
            config: DictConfig,
    ):
        super(SimpleCritic, self).__init__()

        self.aug_state_encoder = StateEncoder(
            obs_dim=obs_dim,
            num_objectives=num_objectives,
            config=config,
        )

        value_output_dim = num_objectives if config.target == 'vector' else 1
        self.value_head = mlp_block(
            input_dim=config.aug_state_encoder.joint_encoder.output_dim,
            output_dim=value_output_dim,
            hidden_dims=config.critic.hidden_dims,
            activation=config.activation,
            final_layer_std=1.0,
        )

    def forward(
            self,
            state: torch.Tensor,
            accrued_reward: torch.Tensor,
            weight: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        feature_vec = self.aug_state_encoder(state, accrued_reward, weight=weight)
        value = self.value_head(feature_vec)
        return value


class SimpleCriticTrainer(Trainer):
    def __init__(
            self,
            critic: SimpleCritic,
            lr: float = 1e-4,
            l2_reg: float = 1e-6,
            epochs: int = 1,
            batch_size: int = 512,
            device: Optional[str] = None,
    ):
        self.critic = critic
        self.optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr, weight_decay=l2_reg)

        self.epochs = epochs
        self.batch_size = batch_size

        self.device = device

    def train(self, dataset: Dataset) -> SimpleCriticTrainResults:
        self.critic.train()
        self.critic.to(self.critic.device)

        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        loss = torch.tensor(0.)
        grad_norm = 0.
        for i in range(self.epochs):
            for states, accrued_rewards, _, returns in dataloader:
                self.optimizer.zero_grad()
                value = self.critic(states, accrued_rewards)
                loss = nn.functional.mse_loss(value, returns)
                loss.backward()
                grad_norm = global_grad_norm(self.critic.parameters())
                self.optimizer.step()

        train_results = SimpleCriticTrainResults(loss=loss.item(), grad_norm=grad_norm)
        self.critic.eval()
        return train_results
