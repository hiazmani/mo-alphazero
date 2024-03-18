import torch
import numpy as np
import torch.nn as nn

from typing import Sequence, Callable


def mlp_block(hidden_dims: Sequence[int], activation_fn: Callable = nn.ReLU) -> nn.Sequential:
    """Create a block of fully connected layers with ReLU activations."""
    layers = []
    for hidden_in, hidden_out in zip(hidden_dims[:-1], hidden_dims[1:]):
        layers.extend([nn.Linear(hidden_in, hidden_out), activation_fn()])
    return nn.Sequential(*layers)


def init_weights(m: nn.Module, std: float = np.sqrt(2.), bias_const: float = 1e-1) -> None:
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight, gain=std)
        torch.nn.init.constant_(m.bias, bias_const)


class EVVN(nn.Module):
    """A multi-objective AlphaZero Extended Vector Value Network."""

    def __init__(self,
                 obs_dim: int,
                 num_objectives: int,
                 num_actions: int,
                 shared_hidden_dims: Sequence[int] = (64, 64),
                 policy_hidden_dims: Sequence[int] = (64,),
                 value_hidden_dims: Sequence[int] = (64,),
                 activation_fn: Callable = nn.ReLU,
                 ):
        super(EVVN, self).__init__()
        aug_obs_dim = obs_dim + num_objectives
        self.shared_layers = mlp_block([aug_obs_dim, ] + list(shared_hidden_dims), activation_fn=activation_fn)

        self.policy_head = nn.Sequential(
            mlp_block(policy_hidden_dims, activation_fn=activation_fn),
            nn.Linear(policy_hidden_dims[-1], num_actions),
            nn.LogSoftmax(dim=-1)
        )

        self.value_head = nn.Sequential(
            mlp_block(value_hidden_dims, activation_fn=activation_fn),
            nn.Linear(value_hidden_dims[-1], num_objectives)
        )

        self.apply(init_weights)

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
