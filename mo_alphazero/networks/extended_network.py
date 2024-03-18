import torch
import torch.nn as nn

from mo_alphazero.networks.shared import mlp_block, layer_init
from typing import Sequence, Callable


class ExtendedNetwork(nn.Module):
    """A multi-objective AlphaZero Extended Network."""

    def __init__(self,
                 obs_dim: int,
                 num_objectives: int,
                 num_actions: int,
                 shared_hidden_dims: Sequence[int] = (64, 64),
                 policy_hidden_dims: Sequence[int] = (64,),
                 value_hidden_dims: Sequence[int] = (64,),
                 activation_fn: Callable = nn.ReLU,
                 ):
        super(ExtendedNetwork, self).__init__()

        aug_obs_dim = obs_dim + num_objectives
        self.shared_layers = mlp_block([aug_obs_dim, ] + list(shared_hidden_dims), activation_fn=activation_fn)

        self.policy_head = nn.Sequential(
            mlp_block(policy_hidden_dims, activation_fn=activation_fn),
            layer_init(nn.Linear(policy_hidden_dims[-1], num_actions), std=0.01)
        )

        self.value_head = nn.Sequential(
            mlp_block(value_hidden_dims, activation_fn=activation_fn),
            layer_init(nn.Linear(value_hidden_dims[-1], num_objectives), std=1.0)
        )

    @staticmethod
    def _preprocess_state(state: torch.Tensor, accrued_reward: torch.Tensor) -> torch.Tensor:
        """Preprocess the state by concatenating the accrued reward."""
        return torch.cat([state, accrued_reward], dim=-1)

    def get_policy(self, state: torch.Tensor, accrued_reward: torch.Tensor) -> torch.Tensor:
        """Get the policy from a state."""
        x = self._preprocess_state(state, accrued_reward)
        x = self.shared_layers(x)
        return self.policy_head(x)

    def get_value(self, state: torch.Tensor, accrued_reward: torch.Tensor) -> torch.Tensor:
        """Get the value from a state."""
        x = self._preprocess_state(state, accrued_reward)
        x = self.shared_layers(x)
        return self.value_head(x)

    def forward(self, state: torch.Tensor, accrued_reward: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Get the policy and value from a state."""
        x = self._preprocess_state(state, accrued_reward)
        x = self.shared_layers(x)
        return self.policy_head(x), self.value_head(x)
