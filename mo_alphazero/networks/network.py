import torch
import numpy as np
import torch.nn as nn

from mo_alphazero.custom_types import TensorState, TensorPolicy, TensorVector
from typing import Tuple


def mlp_block(hidden_dims: Tuple[int, ...]) -> nn.Sequential:
    """Create a block of fully connected layers with ReLU activations."""
    layers = []
    for hidden_in, hidden_out in zip(hidden_dims[:-1], hidden_dims[1:]):
        layers.extend([nn.Linear(hidden_in, hidden_out), nn.ReLU()])
    return nn.Sequential(*layers)


def init_weights(m, std=np.sqrt(2.), bias_const=0.01):
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight, gain=std)
        torch.nn.init.constant_(m.bias, bias_const)


class Network(nn.Module):
    """A multi-objective AlphaZero network."""

    def __init__(self,
                 input_dim: int,
                 num_objectives: int,
                 num_actions: int,
                 shared_hidden_dims: Tuple[int, ...],
                 policy_hidden_dims: Tuple[int, ...],
                 value_hidden_dims: Tuple[int, ...],
                 ):
        super(Network, self).__init__()
        self.shared_layers = mlp_block((input_dim,) + shared_hidden_dims)

        self.policy_head = nn.Sequential(
            mlp_block(policy_hidden_dims),
            nn.Linear(policy_hidden_dims[-1], num_actions),
            nn.LogSoftmax(dim=-1)
        )

        self.value_head = nn.Sequential(
            mlp_block(value_hidden_dims),
            nn.Linear(value_hidden_dims[-1], num_objectives)
        )

        self.apply(init_weights)

    def get_policy(self, state: TensorState) -> TensorPolicy:
        """Get the policy from a state."""
        return self.policy_head(self.shared_layers(state))

    def get_value(self, state: TensorState) -> TensorVector:
        """Get the value from a state."""
        return self.value_head(self.shared_layers(state))

    def forward(self, state: TensorState) -> Tuple[TensorPolicy, TensorVector]:
        """Get the policy and value from a state."""
        shared_out = self.shared_layers(state)
        return self.policy_head(shared_out), self.value_head(shared_out)
