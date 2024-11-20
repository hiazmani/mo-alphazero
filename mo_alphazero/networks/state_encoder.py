import torch
import torch.nn as nn
import numpy as np

from omegaconf import DictConfig
from typing import Optional

from mo_alphazero.networks.shared import mlp_block, conv2d_block


class StateEncoder(nn.Module):
    def __init__(
            self,
            obs_dim: tuple[int, ...],
            num_objectives: int,
            config: DictConfig,
    ):
        super(StateEncoder, self).__init__()
        encoder_config = config.aug_state_encoder

        if config.use_cnn:
            self.state_encoder = conv2d_block(
                input_dim=obs_dim[0],  # Assume that the channels are the first dimension.
                height=obs_dim[1],
                width=obs_dim[2],
                hidden_dims=encoder_config.state_encoder.hidden_dims,
                kernel_sizes=encoder_config.state_encoder.kernel_sizes,
                strides=encoder_config.state_encoder.strides,
                paddings=encoder_config.state_encoder.paddings,
                activation=config.activation,
                normalisation=config.normalisation,
                output_dim=encoder_config.state_encoder.output_dim,
                output_activation=config.activation,
            )
        else:
            self.state_encoder = mlp_block(
                input_dim=np.prod(obs_dim),
                output_dim=encoder_config.state_encoder.output_dim,
                hidden_dims=encoder_config.state_encoder.mlp.hidden_dims,
                activation=config.activation,
                normalisation=config.normalisation,
                output_activation=config.activation,
            )

        self.reward_encoder = mlp_block(
            input_dim=num_objectives,
            output_dim=encoder_config.reward_encoder.output_dim,
            hidden_dims=encoder_config.reward_encoder.hidden_dims,
            activation=config.activation,
            normalisation=config.normalisation,
            output_activation=config.activation,
        )

        aug_state_input_dim = encoder_config.state_encoder.output_dim + encoder_config.reward_encoder.output_dim

        if config.conditioned:
            self.weight_encoder = mlp_block(
                input_dim=num_objectives,
                output_dim=encoder_config.weight_encoder.output_dim,
                hidden_dims=encoder_config.weight_encoder.hidden_dims,
                activation=config.activation,
                normalisation=config.normalisation,
                output_activation=config.activation,
            )
            aug_state_input_dim += encoder_config.weight_encoder.output_dim

        self.aug_state_encoder = mlp_block(
            input_dim=aug_state_input_dim,
            output_dim=encoder_config.joint_encoder.output_dim,
            hidden_dims=encoder_config.joint_encoder.hidden_dims,
            activation=config.activation,
            normalisation=config.normalisation,
            output_activation=config.activation,
        )

    def forward(
            self,
            state: torch.Tensor,
            accrued_reward: torch.Tensor,
            weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Get the augmented state embedding."""
        state_emb = self.state_encoder(state)
        acc_rew_emb = self.reward_encoder(accrued_reward)
        x = torch.cat([state_emb, acc_rew_emb], dim=-1)

        if weight is not None:
            weight_emb = self.weight_encoder(weight)
            x = torch.cat([x, weight_emb], dim=-1)

        aug_state_emb = self.aug_state_encoder(x)
        return aug_state_emb
