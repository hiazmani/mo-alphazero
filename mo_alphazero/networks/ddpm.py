# This file is a modification from: https://github.com/lucidrains/denoising-diffusion-pytorch
# and also https://github.com/conglu1997/SynthER
import math
import torch

import torch.nn.functional as F

from functools import partial
from typing import Optional
from omegaconf import DictConfig
from torch import nn
from torch.amp import autocast
from torch.utils.data import DataLoader, Dataset
from einops import rearrange, reduce, repeat

from mo_alphazero.networks.generative_model import Trainer, GenModel
from mo_alphazero.networks.state_encoder import StateEncoder
from mo_alphazero.utils.custom_types import DDPMTrainResults
from mo_alphazero.utils.functions import global_grad_norm
from mo_alphazero.utils.ddpm_helpers import (
    linear_beta_schedule,
    cosine_beta_schedule,
    default,
    extract,
    prob_mask_like,
    ModelPrediction,
    normalize_to_neg_one_to_one,
    unnormalize_to_zero_to_one
)


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class RandomOrLearnedSinusoidalPosEmb(nn.Module):
    """ following @crowsonkb 's lead with random (learned optional) sinusoidal pos emb """
    """ https://github.com/crowsonkb/v-diffusion-jax/blob/master/diffusion/models/danbooru_128.py#L8 """

    def __init__(
            self,
            dim: int,
            is_random: bool = False,
    ):
        super().__init__()
        assert (dim % 2) == 0
        half_dim = dim // 2
        self.weights = nn.Parameter(torch.randn(half_dim), requires_grad=not is_random)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = rearrange(x, 'b -> b 1')
        freqs = x * rearrange(self.weights, 'd -> 1 d') * 2 * math.pi
        fouriered = torch.cat((freqs.sin(), freqs.cos()), dim=-1)
        fouriered = torch.cat((x, fouriered), dim=-1)
        return fouriered


# Residual MLP of the form x_{L+1} = MLP(LN(x_L)) + x_L
class ResidualBlock(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, activation: str = "relu", layer_norm: bool = True):
        super().__init__()
        self.linear = nn.Linear(dim_in, dim_out, bias=True)
        if layer_norm:
            self.ln = nn.LayerNorm(dim_in)
        else:
            self.ln = torch.nn.Identity()
        self.activation = getattr(F, activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.linear(self.activation(self.ln(x)))


class ResidualMLP(nn.Module):
    def __init__(
            self,
            input_dim: int,
            hidden_dims: list[int],
            output_dim: int,
            activation: str = "relu",
            layer_norm: bool = False,
    ):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            *[ResidualBlock(dim_in, dim_out, activation, layer_norm) for dim_in, dim_out in
              zip(hidden_dims[:-1], hidden_dims[1:])],
            nn.LayerNorm(hidden_dims[-1]) if layer_norm else torch.nn.Identity(),
        )

        self.activation = getattr(F, activation)
        self.final_linear = nn.Linear(hidden_dims[-1], output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.final_linear(self.activation(self.network(x)))


class ResidualMLPDenoiser(nn.Module):
    def __init__(
            self,
            obs_dim: tuple[int, ...],
            num_objectives: int,
            config: DictConfig,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.num_objectives = num_objectives
        self.config = config

        self.cond_drop_prob = config.diffusion.cond_drop_prob

        self.null_aug_state_emb = nn.Parameter(torch.randn(config.aug_state_encoder.joint_encoder.output_dim))
        self.residual_mlp = ResidualMLP(
            input_dim=config.denoiser.time.output_dim,
            hidden_dims=config.denoiser.residual.hidden_dims,
            output_dim=num_objectives,
            activation=config.activation,
            layer_norm=config.normalisation == 'layer',
        )
        proj_in_dim = config.aug_state_encoder.joint_encoder.output_dim + num_objectives
        self.proj = nn.Linear(proj_in_dim, config.denoiser.time.output_dim)

        time_output_dim = config.denoiser.time.output_dim * 2  # scale and shift
        # time embeddings
        if config.denoiser.time.positional_embedding == 'sinusoidal':
            sinu_pos_emb = SinusoidalPosEmb(config.denoiser.time.output_dim)
            fourier_dim = time_output_dim
        elif config.denoiser.time.positional_embedding == 'learned':
            sinu_pos_emb = RandomOrLearnedSinusoidalPosEmb(config.denoiser.time.embed_dim, is_random=False)
            fourier_dim = config.denoiser.time.embed_dim + 1
        elif config.denoiser.time.positional_embedding == 'random':
            sinu_pos_emb = RandomOrLearnedSinusoidalPosEmb(config.denoiser.time.embed_dim, is_random=True)
            fourier_dim = config.denoiser.time.embed_dim + 1
        else:
            raise ValueError(f"Unknown positional embedding type {config.denoiser.time.positional_embedding}")

        self.time_mlp = nn.Sequential(
            sinu_pos_emb,
            nn.Linear(fourier_dim, time_output_dim),
            nn.SiLU(),
            nn.Linear(time_output_dim, time_output_dim)
        )

    def forward_with_cond_scale(
            self,
            x: torch.Tensor,
            time: torch.Tensor,
            aug_state_emb: torch.Tensor,
            cond_scale: float = 1.,
            rescaled_phi: float = 0.,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        logits = self.forward(x, time, aug_state_emb, cond_drop_prob=0.)  # First run with the real class

        if cond_scale == 1:
            return logits, None

        null_logits = self.forward(x, time, aug_state_emb, cond_drop_prob=1.)  # Now run with the null class.
        scaled_logits = null_logits + (logits - null_logits) * cond_scale

        if rescaled_phi == 0.:
            return scaled_logits, null_logits

        # Ensure that scaled logits have the same standard deviation as the real logits.
        std_fn = partial(torch.std, dim=tuple(range(1, scaled_logits.ndim)), keepdim=True)
        rescaled_logits = scaled_logits * (std_fn(logits) / std_fn(scaled_logits))
        # Interpolated between the two.
        interpolated_rescaled_logits = rescaled_logits * rescaled_phi + scaled_logits * (1. - rescaled_phi)

        return interpolated_rescaled_logits, null_logits

    def forward(
            self,
            x: torch.Tensor,
            time: torch.Tensor,
            aug_state_emb: torch.Tensor,
            cond_drop_prob: Optional[float] = None
    ) -> torch.Tensor:
        batch, device = x.shape[0], x.device

        cond_drop_prob = default(cond_drop_prob, self.cond_drop_prob)

        # derive condition, with condition dropout for classifier free guidance
        if cond_drop_prob > 0:
            keep_mask = prob_mask_like((batch,), 1 - cond_drop_prob, device=device)
            null_state_emb = repeat(self.null_aug_state_emb, 'd -> b d', b=batch)
            aug_state_emb = torch.where(
                rearrange(keep_mask, 'b -> b 1'),
                aug_state_emb,
                null_state_emb
            )

        time_emb = self.time_mlp(time)
        scale, shift = time_emb.chunk(2, dim=1)
        x = torch.cat([x, aug_state_emb], dim=-1)
        x = self.proj(x) * (scale + 1) + shift
        out = self.residual_mlp(x)
        return out


class DDPM(GenModel):
    def __init__(
            self,
            obs_dim: tuple[int, ...],
            num_objectives: int,
            config: DictConfig,
    ):
        super().__init__(obs_dim=obs_dim, num_objectives=num_objectives)

        self.cond_drop_prob = config.diffusion.cond_drop_prob

        self.aug_state_encoder = StateEncoder(
            obs_dim=obs_dim,
            num_objectives=num_objectives,
            config=config,
        )

        self.model = ResidualMLPDenoiser(
            obs_dim=obs_dim,
            num_objectives=num_objectives,
            config=config,
        )

        self.normalize = config.diffusion.normalize
        self.cond_scale = config.diffusion.cond_scale
        self.rescaled_phi = config.diffusion.rescaled_phi

        self.maybe_clip = lambda x: x
        if config.diffusion.clip_denoised.enabled:
            self.maybe_clip = lambda x: torch.clamp(
                x,
                min=config.diffusion.clip_denoised.min,
                max=config.diffusion.clip_denoised.max
            )

        beta_schedule = config.diffusion.beta_schedule
        timesteps = config.diffusion.timesteps
        sampling_timesteps = config.diffusion.sampling_timesteps
        ddim_sampling_eta = config.diffusion.ddim_sampling_eta
        offset_noise_strength = config.diffusion.offset_noise_strength
        min_snr_loss_weight = config.diffusion.min_snr_loss_weight
        min_snr_gamma = config.diffusion.min_snr_gamma

        if beta_schedule == 'linear':
            betas = linear_beta_schedule(timesteps)
        elif beta_schedule == 'cosine':
            betas = cosine_beta_schedule(timesteps)
        else:
            raise ValueError(f'unknown beta schedule {beta_schedule}')

        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.)

        timesteps, = betas.shape
        self.num_timesteps = int(timesteps)

        # sampling related parameters
        self.sampling_timesteps = default(sampling_timesteps, timesteps)

        assert self.sampling_timesteps <= timesteps
        self.is_ddim_sampling = self.sampling_timesteps < timesteps
        self.ddim_sampling_eta = ddim_sampling_eta

        # helper function to register buffer from float64 to float32

        register_buffer = lambda name, val: self.register_buffer(name, val.to(torch.float32))

        register_buffer('betas', betas)
        register_buffer('alphas_cumprod', alphas_cumprod)

        # calculations for diffusion q(x_t | x_{t-1}) and others

        register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - alphas_cumprod))
        register_buffer('sqrt_recip_alphas_cumprod', torch.sqrt(1. / alphas_cumprod))
        register_buffer('sqrt_recipm1_alphas_cumprod', torch.sqrt(1. / alphas_cumprod - 1))

        # calculations for posterior q(x_{t-1} | x_t, x_0)

        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)

        # above: equal to 1. / (1. / (1. - alpha_cumprod_tm1) + alpha_t / beta_t)

        register_buffer('posterior_variance', posterior_variance)

        # below: log calculation clipped because the posterior variance is 0 at the beginning of the diffusion chain

        register_buffer('posterior_log_variance_clipped', torch.log(posterior_variance.clamp(min=1e-20)))
        register_buffer('posterior_mean_coef1', betas * torch.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod))
        register_buffer('posterior_mean_coef2', (1. - alphas_cumprod_prev) * torch.sqrt(alphas) / (1. - alphas_cumprod))

        # offset noise strength - 0.1 was claimed ideal

        self.offset_noise_strength = offset_noise_strength

        snr = alphas_cumprod / (1 - alphas_cumprod)  # Signal to noise ratio

        maybe_clipped_snr = snr.clone()
        if min_snr_loss_weight:
            maybe_clipped_snr.clamp_(max=min_snr_gamma)

        loss_weight = maybe_clipped_snr / snr
        register_buffer('loss_weight', loss_weight)

    @property
    def device(self) -> torch.device:
        return self.betas.device

    def predict_start_from_noise(
            self,
            x_t: torch.Tensor,
            t: torch.Tensor,
            noise: torch.Tensor
    ) -> torch.Tensor:
        return (
                extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t -
                extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
        )

    def q_posterior(
            self,
            x_start: torch.Tensor,
            x_t: torch.Tensor,
            t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        posterior_mean = (
                extract(self.posterior_mean_coef1, t, x_t.shape) * x_start +
                extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = extract(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = extract(self.posterior_log_variance_clipped, t, x_t.shape)
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def model_predictions(
            self,
            x: torch.Tensor,
            t: torch.Tensor,
            aug_state_emb: torch.Tensor,
    ) -> ModelPrediction:
        """
        This function computes the model predictions for the denoising diffusion model.
        """
        model_output, model_output_null = self.model.forward_with_cond_scale(
            x,
            t,
            aug_state_emb,
            cond_scale=self.cond_scale,
            rescaled_phi=self.rescaled_phi,
        )
        pred_noise = model_output
        x_start = self.predict_start_from_noise(x, t, pred_noise)
        x_start = self.maybe_clip(x_start)
        return ModelPrediction(pred_noise, x_start)

    def p_mean_variance(
            self,
            x: torch.Tensor,
            t: torch.Tensor,
            aug_state_emb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        This function computes the mean and variance for the model q(x_{t-1} | x_t, x_0).
        """
        preds = self.model_predictions(x, t, aug_state_emb)
        x_start = preds.pred_x_start
        model_mean, posterior_variance, posterior_log_variance = self.q_posterior(x_start=x_start, x_t=x, t=t)
        return model_mean, posterior_variance, posterior_log_variance, x_start

    @torch.no_grad()
    def p_sample(
            self,
            x: torch.Tensor,
            t: int,
            aug_state_emb: torch.Tensor,
    ):
        b, *_, device = *x.shape, x.device
        batched_times = torch.full((x.shape[0],), t, device=x.device, dtype=torch.int64)
        model_mean, _, model_log_variance, x_start = self.p_mean_variance(
            x=x,
            t=batched_times,
            aug_state_emb=aug_state_emb,
        )
        noise = torch.randn_like(x) if t > 0 else 0.  # no noise if t == 0
        # Log variance needs to be square rooted so you first multiply by 0.5 and then exponentiate.
        pred_vec = model_mean + (0.5 * model_log_variance).exp() * noise
        return pred_vec, x_start

    @torch.no_grad()
    def p_sample_loop(
            self,
            aug_state_emb: torch.Tensor,
            shape: tuple[int, ...]
    ) -> torch.Tensor:
        """
        The normal DDPM sampling loop that denoises for all timesteps.
        """
        batch, device = shape[0], self.betas.device

        vec = torch.randn(shape, device=device)

        x_start = None

        for t in reversed(range(0, self.num_timesteps)):
            vec, x_start = self.p_sample(vec, t, aug_state_emb)

        if self.normalize:
            vec = unnormalize_to_zero_to_one(vec)
        return vec

    @torch.no_grad()
    def ddim_sample(
            self,
            aug_state_emb: torch.Tensor,
            shape: tuple[int, ...],
    ) -> torch.Tensor:
        """
        The DDIM sampling loop. This allows to do less denoising steps by recasting the objective.
        """
        batch, device, total_timesteps, sampling_timesteps, eta = shape[
            0], self.betas.device, self.num_timesteps, self.sampling_timesteps, self.ddim_sampling_eta

        times = torch.linspace(-1, total_timesteps - 1,
                               steps=sampling_timesteps + 1)  # [-1, 0, 1, 2, ..., T-1] when sampling_timesteps == total_timesteps
        times = list(reversed(times.int().tolist()))
        time_pairs = list(zip(times[:-1], times[1:]))  # [(T-1, T-2), (T-2, T-3), ..., (1, 0), (0, -1)]

        vec = torch.randn(shape, device=device)

        x_start = None

        for time, time_next in time_pairs:
            time_cond = torch.full((batch,), time, device=device, dtype=torch.int64)
            pred_noise, x_start, *_ = self.model_predictions(
                vec,
                time_cond,
                aug_state_emb,
            )

            if time_next < 0:
                vec = x_start
                continue

            alpha = self.alphas_cumprod[time]
            alpha_next = self.alphas_cumprod[time_next]

            sigma = eta * ((1 - alpha / alpha_next) * (1 - alpha_next) / (1 - alpha)).sqrt()
            c = (1 - alpha_next - sigma ** 2).sqrt()

            noise = torch.randn_like(vec)

            vec = x_start * alpha_next.sqrt() + c * pred_noise + sigma * noise

        if self.normalize:
            vec = unnormalize_to_zero_to_one(vec)
        return vec

    @torch.no_grad()
    def sample(
            self,
            state: torch.Tensor,
            accrued_reward: torch.Tensor,
            weight: Optional[torch.Tensor] = None,
            num_samples: Optional[int] = None,
    ) -> torch.Tensor:
        sample_fn = self.p_sample_loop if not self.is_ddim_sampling else self.ddim_sample
        aug_state_emb = self.aug_state_encoder(state, accrued_reward, weight=weight)
        aug_state_emb, total_samples, final_shape = self._add_sample_dim(aug_state_emb, num_samples)
        samples = sample_fn(aug_state_emb, (total_samples, self.num_objectives))
        return samples.view(final_shape)

    @autocast('cuda', enabled=False)
    def q_sample(
            self,
            x_start: torch.Tensor,
            time: torch.Tensor,
            noise: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        This function computes the noised x at some timestep as: \sqrt{\alpha_t} x_0 + \sqrt{1 - \alpha_t} * epsilon
        """
        noise = default(noise, lambda: torch.randn_like(x_start))

        if self.offset_noise_strength > 0.:
            offset_noise = torch.randn(x_start.shape[:2], device=self.device)
            noise += self.offset_noise_strength * rearrange(offset_noise, 'b d -> b d 1 1')

        return (
                extract(self.sqrt_alphas_cumprod, time, x_start.shape) * x_start +
                extract(self.sqrt_one_minus_alphas_cumprod, time, x_start.shape) * noise
        )

    def p_losses(
            self,
            x_start: torch.Tensor,
            time: torch.Tensor,
            aug_state_emb: torch.Tensor,
    ) -> torch.Tensor:
        noise = torch.randn_like(x_start)
        x = self.q_sample(x_start=x_start, time=time, noise=noise)  # noise sample

        model_out = self.model(x, time=time, aug_state_emb=aug_state_emb)  # The noise predictor function with DDPM.
        loss = F.mse_loss(model_out, noise, reduction='none')
        loss = reduce(loss, 'b ... -> b', 'mean')

        loss = loss * extract(self.loss_weight, time, loss.shape)  # Apply optional weighting dependent on timestep t.
        return loss.mean()

    def forward(
            self,
            value: torch.Tensor,
            state: torch.Tensor,
            accrued_reward: torch.Tensor,
            weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        time = torch.randint(0, self.num_timesteps, (value.shape[0],), device=value.device)
        aug_state_emb = self.aug_state_encoder(state, accrued_reward, weight=weight)
        if self.normalize:
            value = normalize_to_neg_one_to_one(value)
        return self.p_losses(value, time=time, aug_state_emb=aug_state_emb)


class DDPMTrainer(Trainer):
    def __init__(
            self,
            diffusion: DDPM,
            lr: float = 1e-4,
            l2_reg: float = 1e-6,
            epochs: int = 1,
            batch_size: int = 512,
            device: Optional[str] = None,
    ):
        self.diffusion = diffusion
        self.optimizer = torch.optim.Adam(self.diffusion.parameters(), lr=lr, weight_decay=l2_reg)

        self.epochs = epochs
        self.batch_size = batch_size

        self.device = device

    def train(self, dataset: Dataset) -> DDPMTrainResults:
        self.diffusion.train()
        self.diffusion.to(self.diffusion.device)

        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        loss = torch.tensor(0.)
        grad_norm = 0.
        for i in range(self.epochs):
            for batch in dataloader:
                states = batch[0].to(self.device)
                accrued_rewards = batch[1].to(self.device)
                returns = batch[3].to(self.device)
                weights = None if len(batch) < 5 else batch[4].to(self.device)
                self.optimizer.zero_grad()
                loss = self.diffusion(returns, states, accrued_rewards, weight=weights)
                loss.backward()
                grad_norm = global_grad_norm(self.diffusion.parameters())
                self.optimizer.step()

        train_results = DDPMTrainResults(loss=loss.item(), grad_norm=grad_norm)
        self.diffusion.eval()
        return train_results
