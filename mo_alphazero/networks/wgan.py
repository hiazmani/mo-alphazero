import torch
import torch.nn as nn

from typing import Sequence, Callable, Optional

from mo_alphazero.networks.shared import mlp_block, preprocess_state


class WGAN(nn.Module):
    def __init__(
            self,
            obs_dim: int,
            num_objectives: int,
            critic_hidden_dims: Sequence[int] = (64, 64),
            generator_hidden_dims: Sequence[int] = (64, 64),
            critic_activation_fn: Callable = nn.ReLU,
            critic_norm: Optional[str] = None,
            generator_activation_fn: Callable = nn.ReLU,
            generator_norm: Optional[str] = None,
            latent_space: str = 'uniform',
            device='cpu',
    ):
        super(WGAN, self).__init__()

        self.aug_obs_dim = obs_dim + num_objectives
        self.obs_dim = obs_dim
        self.num_objectives = num_objectives
        self.latent_space = latent_space

        critic_input_dim = self.aug_obs_dim + self.num_objectives
        critic_output_dim = 1
        self.critic = nn.Sequential(
            mlp_block(
                input_dim=critic_input_dim,
                hidden_dims=critic_hidden_dims,
                output_dim=critic_output_dim,
                activation_fn=critic_activation_fn,
                normalisation=critic_norm,
            ),
        )

        generator_input_dim = self.aug_obs_dim + 1
        generator_output_dim = self.num_objectives
        self.generator = nn.Sequential(
            mlp_block(
                input_dim=generator_input_dim,
                hidden_dims=generator_hidden_dims,
                output_dim=generator_output_dim,
                activation_fn=generator_activation_fn,
                normalisation=generator_norm,
            ),
        )

        self.latent_space = latent_space
        self.device = device
        self.latent_generator = self._init_latent_generator()

    def _init_latent_generator(self):
        if self.latent_space == 'uniform':
            return lambda x, generator=None: torch.rand(x, generator=generator).to(self.device)
        elif self.latent_space == 'normal':
            return lambda x, generator=None: torch.randn(x, generator=generator).to(self.device)
        else:
            raise ValueError(f"Latent space {self.latent_space} not supported.")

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
