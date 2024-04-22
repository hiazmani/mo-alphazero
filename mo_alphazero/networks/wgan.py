import torch
import torch.nn as nn

from typing import Sequence, Callable, Optional

from mo_alphazero.networks.shared import mlp_block, preprocess_state


class WGAN(nn.Module):
    def __init__(
            self,
            obs_dim: int,
            num_objectives: int,
            num_actions: int,
            critic_hidden_dims: Sequence[int] = (64, 64),
            generator_hidden_dims: Sequence[int] = (64, 64),
            critic_activation_fn: Callable = nn.ReLU,
            generator_activation_fn: Callable = nn.ReLU,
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
        self.critic = nn.Sequential(
            mlp_block(
                input_dim=critic_input_dim,
                hidden_dims=critic_hidden_dims,
                output_dim=critic_output_dim,
                activation_fn=critic_activation_fn
            ),
        )

        generator_input_dim = self.aug_obs_dim + 1
        generator_output_dim = self.num_objectives
        self.generator = nn.Sequential(
            mlp_block(
                input_dim=generator_input_dim,
                hidden_dims=generator_hidden_dims,
                output_dim=generator_output_dim,
                activation_fn=generator_activation_fn
            ),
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

    def forward(
            self,
            state: torch.Tensor,
            accrued_reward: torch.Tensor,
            num_samples: Optional[int] = None,
            generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        return self.forward_generator(state, accrued_reward, num_samples=num_samples, generator=generator)
