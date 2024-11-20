import torch
import torch.nn as nn

from typing import Optional
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset

from mo_alphazero.networks.generative_model import Trainer, GenModel
from mo_alphazero.networks.shared import mlp_block
from mo_alphazero.networks.state_encoder import StateEncoder
from mo_alphazero.utils.custom_types import WGANTrainResults
from mo_alphazero.utils.functions import global_grad_norm


class WGAN(GenModel):
    def __init__(
            self,
            obs_dim: tuple[int, ...],
            num_objectives: int,
            config: DictConfig,
    ):
        super(WGAN, self).__init__(obs_dim=obs_dim, num_objectives=num_objectives)

        self.latent_space = config.latent_space
        self.latent_generator = self._init_latent_generator()

        self.critic_aug_state_encoder = StateEncoder(
            obs_dim=obs_dim,
            num_objectives=num_objectives,
            config=config,
        )
        self.generator_aug_state_encoder = StateEncoder(
            obs_dim=obs_dim,
            num_objectives=num_objectives,
            config=config,
        )

        critic_input_dim = config.aug_state_encoder.joint_encoder.output_dim + num_objectives
        self.critic = nn.Sequential(
            mlp_block(
                input_dim=critic_input_dim,
                hidden_dims=config.critic.hidden_dims,
                output_dim=1,
                activation=config.activation,
                normalisation=config.normalisation,
            ),
        )

        generator_input_dim = config.aug_state_encoder.joint_encoder.output_dim + 1
        self.generator = nn.Sequential(
            mlp_block(
                input_dim=generator_input_dim,
                hidden_dims=config.generator.hidden_dims,
                output_dim=num_objectives,
                activation=config.activation,
                normalisation=config.normalisation,
            ),
        )

    def _init_latent_generator(self):
        if self.latent_space == 'uniform':
            return torch.rand
        elif self.latent_space == 'normal':
            return torch.randn
        else:
            raise ValueError(f"Latent space {self.latent_space} not supported.")

    def forward_critic(
            self,
            vectors: torch.Tensor,
            state: torch.Tensor,
            accrued_reward: torch.Tensor,
            weight: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        feature_vec = self.critic_aug_state_encoder(state, accrued_reward, weight=weight)
        x = torch.cat([vectors, feature_vec], dim=-1)
        return self.critic(x)

    def forward_generator(
            self,
            state: torch.Tensor,
            accrued_reward: torch.Tensor,
            weight: Optional[torch.Tensor] = None,
            num_samples: Optional[int] = None,
    ) -> torch.Tensor:
        feature_vec = self.generator_aug_state_encoder(state, accrued_reward, weight=weight)
        feature_vec, num_samples, final_shape = self._add_sample_dim(feature_vec, num_samples)
        latent_variables = self.latent_generator((num_samples, 1)).to(state.device)
        x = torch.cat([latent_variables, feature_vec], dim=-1)
        return self.generator(x).view(final_shape)

    def sample(
            self,
            state: torch.Tensor,
            accrued_reward: torch.Tensor,
            weight: Optional[torch.Tensor] = None,
            num_samples: Optional[int] = None,
    ) -> torch.Tensor:
        return self.forward_generator(state, accrued_reward, weight=weight, num_samples=num_samples)

    def forward(
            self,
            state: torch.Tensor,
            accrued_reward: torch.Tensor,
            weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.forward_generator(state, accrued_reward, weight=weight)


class WGANTrainer(Trainer):
    def __init__(
            self,
            wgan: WGAN,
            grad_lambda: float = 10.0,
            num_critic_updates: int = 5,
            critic_lr: float = 0.0001,
            generator_lr: float = 0.0001,
            critic_l2_reg: float = 1e-4,
            generator_l2_reg: float = 1e-4,
            epochs: int = 100,
            batch_size: int = 512,
            device: Optional[str] = None,
    ):
        self.wgan = wgan
        self.critic_optimiser = torch.optim.Adam(
            list(self.wgan.critic_aug_state_encoder.parameters()) + list(self.wgan.critic.parameters()),
            lr=critic_lr,
            weight_decay=critic_l2_reg
        )
        self.generator_optimiser = torch.optim.Adam(
            list(self.wgan.generator_aug_state_encoder.parameters()) + list(self.wgan.generator.parameters()),
            lr=generator_lr,
            weight_decay=generator_l2_reg
        )

        self.grad_lambda = grad_lambda
        self.num_critic_updates = num_critic_updates
        self.epochs = epochs
        self.batch_size = batch_size

        self.device = device

    def _gradient_penalty(
            self,
            real_returns: torch.Tensor,
            fake_returns: torch.Tensor,
            states: torch.Tensor,
            accrued_rewards: torch.Tensor,
            weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        epsilon = torch.rand((real_returns.shape[0], 1)).to(self.device)
        x = epsilon * real_returns + (1 - epsilon) * fake_returns
        x_out = self.wgan.forward_critic(x, states, accrued_rewards, weight=weight)
        grads = torch.autograd.grad(
            outputs=x_out,
            inputs=x,
            grad_outputs=torch.ones_like(epsilon),
            create_graph=True,
            retain_graph=True,
        )[0]
        grad_norm = torch.norm(grads, p=2, dim=-1)
        penalty = torch.mean((grad_norm - 1) ** 2)
        return penalty

    def _critic_update(
            self,
            returns: torch.Tensor,
            states: torch.Tensor,
            accrued_rewards: torch.Tensor,
            weight: Optional[torch.Tensor] = None,
    ) -> tuple[float, float, float]:
        """Update the critic using the WGAN update rule."""
        samples = self.wgan.forward_generator(states, accrued_rewards, weight=weight)
        critic_samples = self.wgan.forward_critic(samples, states, accrued_rewards, weight=weight)
        critic_returns = self.wgan.forward_critic(returns, states, accrued_rewards, weight=weight)
        gradient_penalty = self._gradient_penalty(returns, samples, states, accrued_rewards, weight=weight)
        critic_loss = torch.mean(critic_samples - critic_returns + self.grad_lambda * gradient_penalty)
        self.critic_optimiser.zero_grad()
        critic_loss.backward()
        critic_grad_norm = global_grad_norm(self.wgan.critic.parameters())
        self.critic_optimiser.step()
        return critic_loss.item(), gradient_penalty.item(), critic_grad_norm

    def _generator_update(
            self,
            states: torch.Tensor,
            accrued_rewards: torch.Tensor,
            weight: Optional[torch.Tensor] = None,
    ) -> tuple[float, float]:
        """Update the generator using the WGAN update rule."""
        samples = self.wgan.forward_generator(states, accrued_rewards, weight=weight)
        critic_samples = self.wgan.forward_critic(samples, states, accrued_rewards, weight=weight)
        generator_loss = -torch.mean(critic_samples)
        self.generator_optimiser.zero_grad()
        generator_loss.backward()
        generator_grad_norm = global_grad_norm(self.wgan.generator.parameters())
        self.generator_optimiser.step()
        return generator_loss.item(), generator_grad_norm

    def train(self, dataset: Dataset) -> WGANTrainResults:
        self.wgan.train()  # Set the model to training mode.
        self.wgan.to(self.device)  # Move the model to the device.

        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        critic_loss = 0.
        generator_loss = 0.
        gradient_penalty = 0.
        critic_grad_norm = 0.
        generator_grad_norm = 0.
        for _ in range(self.epochs):
            for i in range(self.num_critic_updates):
                batch = next(iter(dataloader))
                states = batch[0].to(self.device)
                accrued_rewards = batch[1].to(self.device)
                returns = batch[3].to(self.device)
                weights = None if len(batch) < 5 else batch[4].to(self.device)

                critic_loss, gradient_penalty, critic_grad_norm = self._critic_update(
                    returns,
                    states,
                    accrued_rewards,
                    weight=weights,
                )

            batch = next(iter(dataloader))
            states = batch[0].to(self.device)
            accrued_rewards = batch[1].to(self.device)
            weights = None if len(batch) < 5 else batch[4].to(self.device)
            generator_loss, generator_grad_norm = self._generator_update(states, accrued_rewards, weight=weights)

        results = WGANTrainResults(
            critic_loss=critic_loss,
            generator_loss=generator_loss,
            gradient_penalty=gradient_penalty,
            generator_grad_norm=generator_grad_norm,
            critic_grad_norm=critic_grad_norm,
        )
        self.wgan.eval()
        return results
