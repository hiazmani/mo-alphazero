import gymnasium as gym

from typing import Optional
from omegaconf import DictConfig

from mo_alphazero.agents.mo_alphazero import MOAlphaZero
from mo_alphazero.agents.dist_agent import DistAgent
from mo_alphazero.utility.utility_function import UtilityFunction


class DistMOAlphaZero(MOAlphaZero, DistAgent):
    """A multi-objective AlphaZero agent with a distributional critic."""

    def __init__(
            self,
            env: gym.Env,
            num_objectives: int,
            gamma: float,
            u_func: UtilityFunction,
            network_config: DictConfig,
            buffer_config: DictConfig,
            num_episodes: int = 50,
            num_rollouts: int = 500,
            q_transform: str = "identity",
            num_samples: int = 10,
            add_dirichlet_noise: bool = True,
            dirichlet_weight: float = 2.5,
            puct_coef: float = 3.0,
            temp: float = 1.0,
            percentile: float = 0.75,
            num_critic_updates: int = 5,
            grad_lambda: float = 10.0,
            epochs: int = 2,
            wgan_epochs: int = 100,
            critic_updates: int = 5,
            generator_updates: int = 1,
            batch_size: int = 32,
            critic_lr: float = 0.0001,
            generator_lr: float = 0.0001,
            policy_lr: float = 0.0001,
            critic_l2_reg: float = 1e-4,
            generator_l2_reg: float = 1e-4,
            policy_l2_reg: float = 1e-4,
            policy_grad_clip: float = 1.0,
            rr_coef: float = 0.5,
            e_coef: float = 0.0,
            device: str = "cpu",
            seed: int = 42,
            checkpoint_dir: str = "checkpoints",
            buffer_dir: str = "replay_buffers",
            exp_id: Optional[str] = None,
    ):
        super().__init__(
            env=env,
            num_objectives=num_objectives,
            gamma=gamma,
            u_func=u_func,
            network_config=network_config,
            buffer_config=buffer_config,
            num_episodes=num_episodes,
            num_rollouts=num_rollouts,
            q_transform=q_transform,
            num_samples=num_samples,
            add_dirichlet_noise=add_dirichlet_noise,
            dirichlet_weight=dirichlet_weight,
            puct_coef=puct_coef,
            temp=temp,
            percentile=percentile,
            num_critic_updates=num_critic_updates,
            grad_lambda=grad_lambda,
            epochs=epochs,
            wgan_epochs=wgan_epochs,
            critic_updates=critic_updates,
            generator_updates=generator_updates,
            batch_size=batch_size,
            critic_lr=critic_lr,
            generator_lr=generator_lr,
            policy_lr=policy_lr,
            critic_l2_reg=critic_l2_reg,
            generator_l2_reg=generator_l2_reg,
            policy_l2_reg=policy_l2_reg,
            policy_grad_clip=policy_grad_clip,
            rr_coef=rr_coef,
            e_coef=e_coef,
            device=device,
            seed=seed,
            checkpoint_dir=checkpoint_dir,
            buffer_dir=buffer_dir,
            exp_id=exp_id,
        )
        self.agent_type = "DistMOAlphaZero"
