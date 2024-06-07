import torch
import torch.nn as nn
import numpy as np

from omegaconf import DictConfig

from mo_alphazero.utils.custom_types import ModelOutput
from mo_alphazero.networks.shared import mlp_block, conv2d_block


class ExtendedNetwork(nn.Module):
    """A multi-objective AlphaZero Extended Network."""

    def __init__(
            self,
            obs_dim: tuple[int, ...],
            num_objectives: int,
            num_actions: int,
            config: DictConfig,
    ):
        super(ExtendedNetwork, self).__init__()

        if config.use_cnn:
            self.state_vec_dim = config.state_encoder.output_dim
            self.state_encoder = conv2d_block(
                input_dim=obs_dim[0],  # Assume that the channels are the last dimension.
                output_dim=self.state_vec_dim,
                height=obs_dim[1],
                width=obs_dim[2],
                hidden_dims=config.state_encoder.hidden_dims,
                kernel_sizes=config.state_encoder.kernel_sizes,
                strides=config.state_encoder.strides,
                paddings=config.state_encoder.paddings,
                activation=config.activation,
                normalisation=config.state_encoder.normalisation,
            )
        else:
            self.state_vec_dim = np.prod(obs_dim)
            self.state_encoder = nn.Sequential()

        self.aug_state_dim = self.state_vec_dim + num_objectives
        self.aug_state_encoder = mlp_block(
            input_dim=self.aug_state_dim,
            output_dim=config.aug_state_encoder.output_dim,
            hidden_dims=config.aug_state_encoder.hidden_dims,
            activation=config.activation,
        )

        self.policy_head = nn.Sequential(
            mlp_block(
                input_dim=config.aug_state_encoder.output_dim,
                output_dim=num_actions,
                hidden_dims=config.policy_hidden_dims,
                activation=config.activation,
                final_layer_std=0.01
            ),
        )

        value_output_dim = num_objectives if config.target == 'vector' else 1
        self.value_head = nn.Sequential(
            mlp_block(
                input_dim=config.aug_state_encoder.output_dim,
                output_dim=value_output_dim,
                hidden_dims=config.value_hidden_dims,
                activation=config.activation,
                final_layer_std=1.0
            ),
        )

        self.rr_head = nn.Sequential(
            mlp_block(
                input_dim=config.aug_state_encoder.output_dim,
                output_dim=1,
                hidden_dims=config.rr_hidden_dims,
                activation=config.activation,
                final_layer_std=1.0
            ),
        )

    def feature_encoder(self, state: torch.Tensor, accrued_reward: torch.Tensor) -> torch.Tensor:
        state_vec = self.state_encoder(state)
        features = torch.cat([state_vec, accrued_reward], dim=-1)
        feature_vec = self.aug_state_encoder(features)
        return feature_vec

    def get_policy(self, state: torch.Tensor, accrued_reward: torch.Tensor) -> torch.Tensor:
        """Get the policy from a state."""
        feature_vec = self.feature_encoder(state, accrued_reward)
        return self.policy_head(feature_vec)

    def get_value(self, state: torch.Tensor, accrued_reward: torch.Tensor) -> torch.Tensor:
        """Get the value from a state."""
        feature_vec = self.feature_encoder(state, accrued_reward)
        return self.value_head(feature_vec).squeeze(-1)

    def get_ranked_rewards(self, state: torch.Tensor, accrued_reward: torch.Tensor) -> torch.Tensor:
        """Get the ranked reward from a state."""
        feature_vec = self.feature_encoder(state, accrued_reward)
        return self.rr_head(feature_vec).squeeze(-1)

    def forward(
            self,
            state: torch.Tensor,
            accrued_reward: torch.Tensor,
            calc_value: bool = True,
            calc_rr: bool = False,
    ) -> ModelOutput:
        """Get the policy and value from a state."""
        feature_vec = self.feature_encoder(state, accrued_reward)
        policy = self.policy_head(feature_vec)
        value = self.value_head(feature_vec).squeeze(-1) if calc_value else None
        rr = self.rr_head(feature_vec).squeeze(-1) if calc_rr else None
        return policy, value, rr
