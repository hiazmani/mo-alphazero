import torch
import torch.nn as nn

from typing import Sequence, Callable

from mo_alphazero.utils.custom_types import ModelOutput
from mo_alphazero.networks.shared import mlp_block, preprocess_state


class ExtendedNetwork(nn.Module):
    """A multi-objective AlphaZero Extended Network."""

    def __init__(
            self,
            obs_dim: int,
            num_objectives: int,
            num_actions: int,
            target: str = 'vector',
            feature_encoder_dims: Sequence[int] = (64, 64),
            policy_hidden_dims: Sequence[int] = (64,),
            value_hidden_dims: Sequence[int] = (64,),
            rr_hidden_dims: Sequence[int] = (64,),
            activation_fn: Callable = nn.ReLU,
    ):
        super(ExtendedNetwork, self).__init__()

        self.aug_obs_dim = obs_dim + num_objectives
        self.output_dim = num_objectives if target == 'vector' else 1

        feature_encoder_dims = [self.aug_obs_dim, ] + list(feature_encoder_dims)
        self.feature_encoder = mlp_block(
            input_dim=self.aug_obs_dim,
            output_dim=feature_encoder_dims[-1],
            hidden_dims=feature_encoder_dims[:-1],
            activation_fn=activation_fn,
        )

        self.policy_head = nn.Sequential(
            mlp_block(
                input_dim=feature_encoder_dims[-1],
                output_dim=num_actions,
                hidden_dims=policy_hidden_dims,
                activation_fn=activation_fn,
                final_layer_std=0.01
            ),
        )

        self.value_head = nn.Sequential(
            mlp_block(
                input_dim=feature_encoder_dims[-1],
                output_dim=self.output_dim,
                hidden_dims=value_hidden_dims,
                activation_fn=activation_fn,
                final_layer_std=1.0
            ),
        )

        self.rr_head = nn.Sequential(
            mlp_block(
                input_dim=feature_encoder_dims[-1],
                output_dim=1,
                hidden_dims=rr_hidden_dims,
                activation_fn=activation_fn,
                final_layer_std=1.0
            ),
        )

    def get_policy(self, state: torch.Tensor, accrued_reward: torch.Tensor) -> torch.Tensor:
        """Get the policy from a state."""
        x = preprocess_state(state, accrued_reward)
        x = self.feature_encoder(x)
        return self.policy_head(x)

    def get_value(self, state: torch.Tensor, accrued_reward: torch.Tensor) -> torch.Tensor:
        """Get the value from a state."""
        x = preprocess_state(state, accrued_reward)
        x = self.feature_encoder(x)
        return self.value_head(x).squeeze(-1)

    def get_ranked_rewards(self, state: torch.Tensor, accrued_reward: torch.Tensor) -> torch.Tensor:
        """Get the ranked reward from a state."""
        x = preprocess_state(state, accrued_reward)
        x = self.feature_encoder(x)
        return self.rr_head(x).squeeze(-1)

    def forward(
            self,
            state: torch.Tensor,
            accrued_reward: torch.Tensor,
            calc_value: bool = True,
            calc_rr: bool = False,
    ) -> ModelOutput:
        """Get the policy and value from a state."""
        x = preprocess_state(state, accrued_reward)
        x = self.feature_encoder(x)
        policy = self.policy_head(x)
        value = self.value_head(x).squeeze(-1) if calc_value else None
        rr = self.rr_head(x).squeeze(-1) if calc_rr else None
        return policy, value, rr
