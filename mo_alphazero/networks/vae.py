import torch
import torch.nn as nn

from typing import Optional
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset

from mo_alphazero.networks.generative_model import Trainer, GenModel
from mo_alphazero.networks.shared import mlp_block
from mo_alphazero.networks.state_encoder import StateEncoder
from mo_alphazero.utils.custom_types import VAETrainResults
from mo_alphazero.utils.functions import global_grad_norm


class VAE(GenModel):
    def __init__(
            self,
            obs_dim: tuple[int, ...],
            num_objectives: int,
            config: DictConfig,
    ):
        super(VAE, self).__init__(obs_dim=obs_dim, num_objectives=num_objectives)

        self.latent_dim = config.vae.latent_dim

        self.aug_state_encoder = StateEncoder(
            obs_dim=obs_dim,
            num_objectives=num_objectives,
            config=config,
        )

        self.encoder_block = mlp_block(
            input_dim=num_objectives + config.aug_state_encoder.joint_encoder.output_dim,
            output_dim=config.vae.encoder.hidden_dims[-1],
            hidden_dims=config.vae.encoder.hidden_dims[:-1],
            activation=config.activation,
            normalisation=config.normalisation,
            output_activation=config.activation,
        )
        self.encoder_mu = nn.Linear(config.vae.encoder.hidden_dims[-1], self.latent_dim)
        self.encoder_log_var = nn.Linear(config.vae.encoder.hidden_dims[-1], self.latent_dim)

        self.decoder_mlp = mlp_block(
            input_dim=self.latent_dim + config.aug_state_encoder.joint_encoder.output_dim,
            output_dim=num_objectives,
            hidden_dims=config.vae.decoder.hidden_dims,
            activation=config.activation,
            normalisation=config.normalisation,
            output_activation=None,
        )

    @staticmethod
    def reparameterize(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def sample(
            self,
            state: torch.Tensor,
            accrued_reward: torch.Tensor,
            weight: Optional[torch.Tensor] = None,
            num_samples: Optional[int] = None,
    ) -> torch.Tensor:
        aug_state_emb = self.aug_state_encoder(state, accrued_reward, weight=weight)
        aug_state_emb, total_samples, final_shape = self._add_sample_dim(aug_state_emb, num_samples)
        z = torch.randn(aug_state_emb.shape[0], self.latent_dim).to(state.device)
        return self.decoder(z, aug_state_emb).view(final_shape)

    def encoder(
            self,
            value: torch.Tensor,
            aug_state_emb: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([value, aug_state_emb], dim=-1)
        x = self.encoder_block(x)
        mu = self.encoder_mu(x)
        log_var = self.encoder_log_var(x)
        return mu, log_var

    def decoder(
            self,
            z: torch.Tensor,
            aug_state_emb: torch.Tensor
    ) -> torch.Tensor:
        x = torch.cat([z, aug_state_emb], dim=-1)
        return self.decoder_mlp(x)

    def forward(
            self,
            value: torch.Tensor,
            state: torch.Tensor,
            accrued_reward: torch.Tensor,
            weight: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        aug_state_emb = self.aug_state_encoder(state, accrued_reward, weight=weight)
        mu, log_var = self.encoder(value, aug_state_emb)
        z = self.reparameterize(mu, log_var)
        reconstructed = self.decoder(z, aug_state_emb)
        return reconstructed, mu, log_var


class VAETrainer(Trainer):
    def __init__(
            self,
            vae: VAE,
            lr: float = 1e-4,
            l2_reg: float = 1e-6,
            epochs: int = 1,
            batch_size: int = 512,
            device: Optional[str] = None,
    ):
        self.vae = vae
        self.optimizer = torch.optim.Adam(self.vae.parameters(), lr=lr, weight_decay=l2_reg)

        self.epochs = epochs
        self.batch_size = batch_size

        self.device = device

    @staticmethod
    def calc_kl_loss(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        kl_loss = torch.mean(-0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp(), dim=1), dim=0)
        return kl_loss

    def train(self, dataset: Dataset) -> VAETrainResults:
        self.vae.train()
        self.vae.to(self.device)

        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        loss = torch.tensor(0.)
        kl_loss = torch.tensor(0.)
        reconstruction_loss = torch.tensor(0.)
        grad_norm = 0.
        for i in range(self.epochs):
            for batch in dataloader:
                states = batch[0].to(self.device)
                accrued_rewards = batch[1].to(self.device)
                returns = batch[3].to(self.device)
                weights = None if len(batch) < 5 else batch[4].to(self.device)

                self.optimizer.zero_grad()
                reconstructed_returns, mu, log_var = self.vae(returns, states, accrued_rewards, weight=weights)
                kl_loss = self.calc_kl_loss(mu, log_var)
                reconstruction_loss = nn.functional.mse_loss(reconstructed_returns, returns)
                loss = reconstruction_loss + kl_loss
                loss.backward()
                grad_norm = global_grad_norm(self.vae.parameters())
                self.optimizer.step()

        train_results = VAETrainResults(
            loss=loss.item(),
            kl_loss=kl_loss.item(),
            reconstruction_loss=reconstruction_loss.item(),
            grad_norm=grad_norm
        )
        self.vae.eval()
        return train_results
