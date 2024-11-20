import torch
import torch.nn as nn

from omegaconf import DictConfig
from typing import Optional

from mo_alphazero.networks.shared import mlp_block
from mo_alphazero.networks.state_encoder import StateEncoder


class Policy(nn.Module):
    """A policy network."""

    def __init__(
            self,
            obs_dim: tuple[int, ...],
            num_objectives: int,
            num_actions: int,
            config: DictConfig,
    ):
        super(Policy, self).__init__()

        self.aug_state_encoder = StateEncoder(
            obs_dim=obs_dim,
            num_objectives=num_objectives,
            config=config,
        )

        self.policy_head = mlp_block(
            input_dim=config.aug_state_encoder.joint_encoder.output_dim,
            output_dim=num_actions,
            hidden_dims=config.policy.hidden_dims,
            activation=config.activation,
            final_layer_std=0.01
        )

    def forward(
            self,
            state: torch.Tensor,
            accrued_reward: torch.Tensor,
            weight: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        feature_vec = self.aug_state_encoder(state, accrued_reward, weight=weight)
        policy = self.policy_head(feature_vec)
        return policy
