import torch
import torch.nn as nn

from mo_alphazero.networks.shared import mlp_block, layer_init, preprocess_state
from typing import Sequence, Callable, Optional


class WGAN(nn.Module):
    def __init__(
            self,
            obs_dim: int,
            num_objectives: int,
            num_actions: int,
            critic_hidden_dims: Sequence[int] = (64, 64),
            generator_hidden_dims: Sequence[int] = (64, 64),
            policy_hidden_dims: Sequence[int] = (64,),
            critic_activation_fn: Callable = nn.ReLU,
            generator_activation_fn: Callable = nn.ReLU,
            policy_activation_fn: Callable = nn.ReLU,
            latent_space: str = 'uniform',
    ):
        super(WGAN, self).__init__()

        self.aug_obs_dim = obs_dim + num_objectives
        self.obs_dim = obs_dim
        self.num_objectives = num_objectives
        self.num_actions = num_actions
        self.latent_space = latent_space

        critic_input_dim = self.aug_obs_dim + self.num_objectives
        critic_output_dim = 1
        generator_input_dim = self.aug_obs_dim + 1
        generator_output_dim = self.num_objectives
        policy_input_dim = self.aug_obs_dim
        policy_output_dim = self.num_actions

        self.critic = nn.Sequential(
            mlp_block([critic_input_dim, ] + list(critic_hidden_dims), activation_fn=critic_activation_fn),
            nn.Linear(critic_hidden_dims[-1], critic_output_dim),
        )
        self.generator = nn.Sequential(
            mlp_block([generator_input_dim, ] + list(generator_hidden_dims), activation_fn=generator_activation_fn),
            layer_init(nn.Linear(generator_hidden_dims[-1], generator_output_dim), std=1.0),
        )
        self.policy = nn.Sequential(
            mlp_block([policy_input_dim, ] + list(policy_hidden_dims), activation_fn=policy_activation_fn),
            layer_init(nn.Linear(policy_hidden_dims[-1], policy_output_dim), std=0.01),
        )
        self.latent_generator = self._init_latent_generator(latent_space)

    def _init_latent_generator(self, latent_space: str):
        if latent_space == 'uniform':
            return torch.rand
        elif latent_space == 'normal':
            return torch.randn
        else:
            raise ValueError(f"Latent space {latent_space} not supported.")

    def forward_critic(self, vectors: torch.Tensor, state: torch.Tensor, accrued_reward: torch.Tensor) -> torch.Tensor:
        x = preprocess_state(state, accrued_reward)
        x = torch.cat([vectors, x], dim=-1)
        return self.critic(x)

    def forward_generator(
            self,
            state: torch.Tensor,
            accrued_reward: torch.Tensor,
            num_samples: Optional[int] = None,
            generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        x = preprocess_state(state, accrued_reward)
        if num_samples is None:
            if x.ndim == 1:  # Single sample
                num_samples = 1
            else:  # Batch of samples
                num_samples = x.shape[0]
        else:
            x = torch.broadcast_to(x, (num_samples,) + x.shape)
        latent_variables = self.latent_generator((num_samples, 1), generator=generator)
        x = torch.cat([x, latent_variables], dim=-1)
        return self.generator(x)

    def get_policy(self, state: torch.Tensor, accrued_reward: torch.Tensor) -> torch.Tensor:
        """Get the policy from a state."""
        x = preprocess_state(state, accrued_reward)
        return self.policy(x)

    def forward(
            self,
            state: torch.Tensor,
            accrued_reward: torch.Tensor,
            num_samples: Optional[int] = None,
            generator: Optional[torch.Generator] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        policy = self.get_policy(state, accrued_reward)
        value_samples = self.forward_generator(state, accrued_reward, num_samples=num_samples, generator=generator)
        return policy, value_samples
