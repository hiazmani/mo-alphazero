import torch
import torch.nn as nn
import torch.nn.functional as F

from mo_alphazero.networks.shared import mlp_block, init_weights
from typing import Sequence, Callable


class WGAN(nn.Module):
    def __init__(self,
                 obs_dim: int,
                 num_objectives: int,
                 num_actions: int,
                 critic_hidden_dims: Sequence[int] = (64, 64),
                 generator_hidden_dims: Sequence[int] = (64, 64),
                 activation_fn: Callable = nn.ReLU,
                 ):
        super(WGAN, self).__init__()

        self.obs_dim = obs_dim
        self.num_objectives = num_objectives
        self.num_actions = num_actions
        self.critic_hidden_dims = critic_hidden_dims
        self.generator_hidden_dims = generator_hidden_dims
        self.activation_fn = activation_fn

        self.critic = nn.Sequential(
            mlp_block(critic_hidden_dims, activation_fn=activation_fn),
            nn.Linear(critic_hidden_dims[-1], num_actions),
        )
        self.generator = nn.Sequential(
            mlp_block(generator_hidden_dims, activation_fn=activation_fn),
            nn.Linear(generator_hidden_dims[-1], num_actions),
        )

        self.apply(init_weights)

    def _init_critic(self):
        return mlp_block([self.obs_dim + self.num_objectives + self.num_actions, ] + list(self.critic_hidden_dims), activation_fn=self.activation_fn)

    def _init_generator(self):
        return mlp_block([self.obs_dim + self.num_objectives + self.num_actions, ] + list(self.generator_hidden_dims), activation_fn=self.activation_fn)

    def _preprocess(self, state: torch.Tensor, accrued_reward: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Preprocess the state by concatenating the accrued reward and action."""
        action = F.one_hot(action, self.num_actions)
        return torch.cat([state, accrued_reward, action], dim=-1)

    def gradient_penalty(self, real, fake):
        epsilon = torch.rand(real.shape[:-1])
        x = epsilon * real + (1 - epsilon) * fake
        out = self.critic(x)
        grad_norm = torch.norm(out.grad, dim=-1)
        penalty = (grad_norm - 1) ** 2
        return penalty

    def critic(self, vectors: torch.Tensor) -> torch.Tensor:
        return self.critic(vectors)

    def generator(self, state: torch.Tensor, accrued_reward: torch.Tensor, action: torch.Tensor):
        x = self._preprocess(state, accrued_reward, action)
        noise = torch.rand(x.shape[:-1])
        x = torch.cat([x, noise], dim=-1)
        return self.generator(x)
