import torch
import gymnasium as gym
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

from typing import Optional, Any
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from mo_alphazero.utils.custom_types import State, Vector, Policy, ScalarTrainResults, Checkpoint, Episode
from mo_alphazero.agents.mo_gumbelzero import MOGumbelZero
from mo_alphazero.utility.utility_function import UtilityFunction
from mo_alphazero.trees.scalar_node import ScalarNode
from mo_alphazero.networks import init_network


class ScalarMOGumbelZero(MOGumbelZero):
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
            batch_size: int = 32,
            epochs: int = 2,
            lr: float = 0.0001,
            l2_reg: float = 1e-4,
            grad_clip: float = 1.0,
            v_coef: float = 0.5,
            e_coef: float = 0.0,
            device: str = "cpu",
            seed: int = 42,
            checkpoint_dir: str = "checkpoints",
            buffer_dir: str = "replay_buffers",
            agent_type: str = "scalar_mo_az",
            exp_id: Optional[str] = None,
    ):
        super(ScalarMOGumbelZero, self).__init__(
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
            device=device,
            seed=seed,
            checkpoint_dir=checkpoint_dir,
            buffer_dir=buffer_dir,
            agent_type=agent_type,
            exp_id=exp_id,
        )

        # Algorithm specific parameters.
        self.lr = lr
        self.l2_reg = l2_reg
        self.grad_clip = grad_clip
        self.v_coef = v_coef
        self.e_coef = e_coef

        # Initialise the model and optimizer.
        self.model = init_network(
            obs_dim=self.obs_dim,
            num_objectives=self.num_objectives,
            num_actions=self.num_actions,
            config=network_config
        )
        self.optimiser = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=l2_reg)

    def config(self) -> dict:
        """Get the config of the algorithm."""
        config = super(ScalarMOGumbelZero, self).config()
        return {
            **config,
            "epochs": self.epochs,
            "lr": self.lr,
            "l2_reg": self.l2_reg,
            "grad_clip": self.grad_clip,
            "v_coef": self.v_coef,
            "e_coef": self.e_coef,
        }

    def load_last_checkpoint(self):
        chkpt = self.checkpointer.load_last_checkpoint()
        if chkpt is None:
            return
        self.model.load_state_dict(chkpt.models["model"])
        self.optimiser.load_state_dict(chkpt.optimisers["optimiser"])

    def save_checkpoint(self):
        chkpt = Checkpoint(
            models={"model": self.model.state_dict()},
            optimisers={"optimiser": self.optimiser.state_dict()})
        self.checkpointer.save_checkpoint(chkpt)

    def train(self) -> list[ScalarTrainResults]:
        # target = F.softmax(logits + self._sigma(self._complete_q_values()))
        # loss = F.kl_div(logits, target, reduction='batchmean', log_target=True)
        results = []
        train_results = ScalarTrainResults(
            epoch=0,
            u0=0.0,
            loss=0.0,
            value_loss=0.0,
            policy_loss=0.0,
            entropy_loss=0.0,
            grad_norm=0.0,
        )
        results.append(train_results)
        self.save_checkpoint()
        return results

    def get_logits_and_value(self, state: State, accrued_reward: Vector) -> tuple[Policy, Vector]:
        """Get the policy logits and value of the state."""
        tensor_state = torch.tensor(state, dtype=torch.float32)
        tensor_ar = torch.tensor(accrued_reward, dtype=torch.float32)
        policy_logprobs, value = self.model(tensor_state, tensor_ar)
        return policy_logprobs.to("cpu").detach().numpy(), value.to("cpu").detach().numpy()

    def policy_expected_utility(self) -> tuple[float, Any]:
        """Compute the expected utility of the current policy."""
        state, accrued_reward, _ = self._reset_env()
        _, u0 = self.get_logits_and_value(state, accrued_reward)
        return float(u0), None

    def _raw_utilities(self, x: np.ndarray, normalise: bool = False) -> np.ndarray:
        """Compute the raw utilities."""
        return x

    def _terminal_node_value(self, total_reward: Vector) -> Vector:
        """Compute the value of a terminal node."""
        return self.u_func(total_reward)

    def _add_to_buffer(self, episode: Episode, total_return: Vector):
        """Add the episode to the replay buffer."""
        self.buffer.add(episode, self.u_func(total_return))

    def _init_root_node(
            self,
            accrued_reward: Vector,
            value: Vector,
            prior_logits: Policy,
            root_valid_actions: np.ndarray,
    ) -> ScalarNode:
        """Initializes tree state at search root."""
        return ScalarNode(
            parent_action=-1,
            accrued_reward=accrued_reward,
            value=value,
            children_prior_logits=prior_logits,
            valid_actions=root_valid_actions,
            parent=None,
            num_objectives=self.num_objectives,
            gamma=self.gamma,
        )
