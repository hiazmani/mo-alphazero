import torch
import torch.nn as nn
import numpy as np

from typing import Optional
from omegaconf import DictConfig

from mo_alphazero.networks.shared import mlp_block, conv2d_block


class WGAN(nn.Module):
    def __init__(
            self,
            obs_dim: tuple[int, ...],
            num_objectives: int,
            config: DictConfig,
    ):
        super(WGAN, self).__init__()

        if config.use_cnn:
            self.critic_state_vec_dim = config.critic.state_encoder.output_dim
            self.critic_state_encoder = conv2d_block(
                input_dim=obs_dim[0],  # Assume that the channels are the last dimension.
                output_dim=self.critic_state_vec_dim,
                height=obs_dim[1],
                width=obs_dim[2],
                hidden_dims=config.critic.state_encoder.hidden_dims,
                kernel_sizes=config.critic.state_encoder.kernel_sizes,
                strides=config.critic.state_encoder.strides,
                paddings=config.critic.state_encoder.paddings,
                activation=config.critic.activation,
                normalisation=config.critic.state_encoder.normalisation,
            )
            self.generator_state_vec_dim = config.generator.state_encoder.output_dim
            self.generator_state_encoder = conv2d_block(
                input_dim=obs_dim[0],  # Assume that the channels are the last dimension.
                output_dim=self.generator_state_vec_dim,
                height=obs_dim[1],
                width=obs_dim[2],
                hidden_dims=config.generator.state_encoder.hidden_dims,
                kernel_sizes=config.generator.state_encoder.kernel_sizes,
                strides=config.generator.state_encoder.strides,
                paddings=config.generator.state_encoder.paddings,
                activation=config.generator.activation,
                normalisation=config.generator.state_encoder.normalisation,
            )
        else:
            self.critic_state_vec_dim = np.prod(obs_dim)
            self.generator_state_vec_dim = np.prod(obs_dim)
            self.critic_state_encoder = nn.Sequential()
            self.generator_state_encoder = nn.Sequential()

        critic_input_dim = self.critic_state_vec_dim + num_objectives + num_objectives
        self.critic = nn.Sequential(
            mlp_block(
                input_dim=critic_input_dim,
                hidden_dims=config.critic.hidden_dims,
                output_dim=1,
                activation=config.critic.activation,
                normalisation=config.critic.normalisation,
            ),
        )

        generator_input_dim = self.generator_state_vec_dim + num_objectives + 1
        self.generator = nn.Sequential(
            mlp_block(
                input_dim=generator_input_dim,
                hidden_dims=config.generator.hidden_dims,
                output_dim=num_objectives,
                activation=config.generator.activation,
                normalisation=config.generator.normalisation,
            ),
        )

        self.latent_space = config.latent_space
        self.latent_generator = self._init_latent_generator()

    def _init_latent_generator(self):
        if self.latent_space == 'uniform':
            return torch.rand
        elif self.latent_space == 'normal':
            return torch.randn
        else:
            raise ValueError(f"Latent space {self.latent_space} not supported.")

    def forward_critic(self, vectors: torch.Tensor, state: torch.Tensor, accrued_reward: torch.Tensor) -> torch.Tensor:
        state_vec = self.critic_state_encoder(state)
        x = torch.cat([vectors, state_vec, accrued_reward], dim=-1)
        return self.critic(x)

    def forward_generator(
            self,
            state: torch.Tensor,
            accrued_reward: torch.Tensor,
            num_samples: Optional[int] = None,
            generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        state_vec = self.generator_state_encoder(state)
        aug_state_vec = torch.cat([state_vec, accrued_reward], dim=-1)

        if num_samples is None:
            num_samples = aug_state_vec.shape[0]
        else:
            aug_state_vec = torch.broadcast_to(aug_state_vec, (num_samples,) + aug_state_vec.shape)

        latent_variables = self.latent_generator((num_samples, 1), generator=generator)
        if state.is_cuda:
            latent_variables = latent_variables.to(state.device)

        x = torch.cat([latent_variables, aug_state_vec], dim=-1)
        return self.generator(x)

    def forward(
            self,
            state: torch.Tensor,
            accrued_reward: torch.Tensor,
            num_samples: Optional[int] = None,
            generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        return self.forward_generator(state, accrued_reward, num_samples=num_samples, generator=generator)
