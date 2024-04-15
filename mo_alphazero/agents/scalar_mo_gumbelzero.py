import torch
import gymnasium as gym
import torch.nn.functional as F

from typing import Optional
from omegaconf import DictConfig

from mo_alphazero.agents.mo_gumbelzero import MOGumbelZero
from mo_alphazero.agents.scalar_agent import ScalarAgent
from mo_alphazero.utility.utility_function import UtilityFunction


class ScalarMOGumbelZero(MOGumbelZero, ScalarAgent):
    """A multi-objective AlphaZero agent that uses an extended network and predicts utilities directly."""

    def __init__(
            self,
            env: gym.Env,
            num_objectives: int,
            gamma: float,
            u_func: UtilityFunction,
            network_config: DictConfig,
            buffer_config: DictConfig,
            num_episodes: int = 50,
            num_rollouts: int = 1000,
            max_num_considered_actions: int = 10,
            q_transform: str = "gumbel",
            add_dirichlet_noise: bool = True,
            dirichlet_weight: float = 2.5,
            gumbel_scale: float = 1.0,
            c_visit: float = 50.0,
            c_scale: float = 0.1,
            temp: float = 1.0,
            epochs: int = 2,
            batch_size: int = 32,
            lr: float = 0.0001,
            l2_reg: float = 1e-4,
            grad_clip: float = 1.0,
            v_coef: float = 0.5,
            e_coef: float = 0.0,
            device: str = "cpu",
            seed: int = 42,
            checkpoint_dir: str = "checkpoints",
            buffer_dir: str = "replay_buffers",
            agent_type: str = "scalar_mo_gumbel",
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
            max_num_considered_actions=max_num_considered_actions,
            q_transform=q_transform,
            add_dirichlet_noise=add_dirichlet_noise,
            dirichlet_weight=dirichlet_weight,
            gumbel_scale=gumbel_scale,
            c_visit=c_visit,
            c_scale=c_scale,
            temp=temp,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            l2_reg=l2_reg,
            grad_clip=grad_clip,
            v_coef=v_coef,
            e_coef=e_coef,
            device=device,
            seed=seed,
            checkpoint_dir=checkpoint_dir,
            buffer_dir=buffer_dir,
            agent_type=agent_type,
            exp_id=exp_id,
        )

    def config(self) -> dict:
        """Get the config of the algorithm."""
        config = super().config()
        return {
            **config,
        }

    def policy_loss(
            self,
            target_policies: torch.Tensor,
            pred_policies: torch.Tensor,
            pred_log_policies: torch.Tensor
    ) -> torch.Tensor:
        """Compute the policy loss for Gumbel zero."""
        return F.kl_div(pred_log_policies, target_policies, reduction="batchmean")
