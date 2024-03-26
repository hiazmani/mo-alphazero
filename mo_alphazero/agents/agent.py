import torch
import uuid
import gymnasium as gym
import numpy as np
import torch.nn as nn

from typing import Optional, Sequence, Iterator
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from mo_alphazero.utils.custom_types import (
    State,
    Action,
    Vector,
    Policy,
    Transition,
    Episode,
    RolloutResults,
    TrainResults,
    PolicyFunc,
)
from mo_alphazero.experiments.checkpointer import Checkpointer
from mo_alphazero.data.replay_buffer import ReplayBuffer
from mo_alphazero.utility.utility_function import UtilityFunction
from mo_alphazero.trees.tree import Node

"""
WARNING: This code relies critically on deepcopy to make an exact copy of the environment at its current state. However,
the gymnasium environments use EZPickle which directly conflicts with this purpose. To avoid this, remove the EZPickle 
inheritance.
"""


class Agent:
    """A multi-objective AlphaZero agent that uses a distributional critic."""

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
            add_dirichlet_noise: bool = True,
            dirichlet_weight: float = 2.5,
            temp: float = 1.0,
            batch_size: int = 32,
            epochs: int = 2,
            l2_reg: float = 1e-4,
            grad_clip: float = 1.0,
            v_coef: float = 0.5,
            e_coef: float = 0.0,
            device: str = "cpu",
            seed: int = 42,
            checkpoint_dir: str = "checkpoints",
            buffer_dir: str = "replay_buffers",
            agent_type: str = "mo_az",
            exp_id: Optional[str] = None,
    ):
        self.env = env
        self.num_objectives = num_objectives
        self.gamma = gamma
        self.u_func = u_func
        self.network_config = network_config
        self.buffer_config = buffer_config
        self.num_episodes = num_episodes
        self.num_rollouts = num_rollouts
        self.add_dirichlet_noise = add_dirichlet_noise
        self.dirichlet_weight = dirichlet_weight
        self.temp = temp
        self.batch_size = batch_size
        self.epochs = epochs
        self.l2_reg = l2_reg
        self.grad_clip = grad_clip
        self.v_coef = v_coef
        self.e_coef = e_coef
        self.device = device
        self.seed = seed
        self.chkpt_dir = checkpoint_dir
        self.buffer_dir = buffer_dir
        self.agent_type = agent_type
        self.exp_id = exp_id if exp_id is not None else str(uuid.uuid4())

        # Set the random number generators.
        self.np_generator = np.random.default_rng(self.seed)
        self.torch_generator = torch.Generator(device=self.device)
        self.torch_generator.manual_seed(self.seed)

        # Extract environment properties.
        self.obs_dim = env.observation_space.shape[0]
        assert isinstance(env.action_space, gym.spaces.Discrete)
        self.num_actions = env.action_space.n

        # Initialise the buffer.
        self.buffer = ReplayBuffer(
            exp_id=exp_id,
            num_objectives=self.num_objectives,
            gamma=self.gamma,
            keep_iters=buffer_config.keep_iters,
            real_frac=buffer_config.real_frac,
            real_frac_decay=buffer_config.real_frac_decay,
            buffer_dir=self.buffer_dir
        )

        # Initialise the checkpointer.
        self.checkpointer = Checkpointer(exp_id=exp_id, checkpoint_dir=self.chkpt_dir)

        # Initialise MCTS components.
        self.train_epoch = 0
        self.mcts_env = env

    def config(self) -> dict:
        """Get the config of the algorithm."""
        u_config = self.u_func.config()
        net_config = OmegaConf.to_container(self.network_config, resolve=True)
        buffer_config = OmegaConf.to_container(self.buffer_config, resolve=True)
        exp_config = {
            'num_objectives': self.num_objectives,
            'gamma': self.gamma,
            'num_episodes': self.num_episodes,
            'num_rollouts': self.num_rollouts,
            'add_dirichlet_noise': self.add_dirichlet_noise,
            'dirichlet_weight': self.dirichlet_weight,
            'temp': self.temp,
            'batch_size': self.batch_size,
            'epochs': self.epochs,
            'l2_reg': self.l2_reg,
            'grad_clip': self.grad_clip,
            'v_coef': self.v_coef,
            'e_coef': self.e_coef,
            'device': self.device,
            'seed': self.seed,
            'checkpoint_dir': self.chkpt_dir,
            'buffer_dir': self.buffer_dir,
            'agent_type': self.agent_type,
            'exp_id': self.exp_id,
        }
        return {**exp_config, **u_config, **net_config, **buffer_config}

    @staticmethod
    def _compute_grad_norm(parameters: Iterator[nn.Parameter]) -> float:
        """Compute the gradient norm of the model parameters."""
        total_norm = 0
        for p in parameters:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
        return total_norm ** (1. / 2)

    def load_last_checkpoint(self):
        """Load the last checkpoint."""
        raise NotImplementedError

    def train(self) -> list[TrainResults]:
        raise NotImplementedError

    def prior_policy(self, state: State, accrued_reward: Vector) -> tuple[Policy, Vector]:
        raise NotImplementedError

    def greedy_prior_policy(self, state: State, accrued_reward: Vector) -> tuple[Policy, Vector]:
        raise NotImplementedError

    def _bootstrap(self, reward: Vector, next_state: State, next_accrued_reward: Vector) -> Vector:
        """Bootstrap the value prediction."""
        raise NotImplementedError

    def _select(self, current_node: Node) -> tuple[Node, Action, State, Vector, bool, bool, bool]:
        """Select the next node to expand."""
        raise NotImplementedError

    def _expand(self,
                current_node: Node,
                action: Action,
                next_state: State,
                reward: Vector,
                terminated: bool,
                truncated: bool) -> Node:
        """Expand the current node."""
        raise NotImplementedError

    def _backup(self, current_node: Node):
        """Backup the value of the current node."""
        raise NotImplementedError

    def _add_dirichlet_noise(self, prior_logits: Policy) -> Policy:
        dirichlet_noise = self.np_generator.dirichlet(self.dirichlet_weight * np.ones(self.num_actions))
        prior_logits = (1 - self.dirichlet_weight) * prior_logits + self.dirichlet_weight * dirichlet_noise
        return prior_logits

    def _instantiate_tree_from_root(self, root_state: State, accrued_reward: Vector):
        """Instantiate the tree from the root."""
        raise NotImplementedError

    def mcts_policy(self, state: State, accrued_reward: Vector) -> tuple[Policy, Vector]:
        raise NotImplementedError

    def _reset_env(self) -> tuple[State, Vector, int]:
        """Reset the environment and return the initial state."""
        state, _ = self.env.reset()
        accrued_reward = np.zeros(self.num_objectives)
        return state, accrued_reward, 0

    def _collect_episode(self, get_policy_and_value: PolicyFunc) -> tuple[Episode, Vector]:
        transitions = []
        state, accrued_reward, timestep = self._reset_env()

        while 1:
            policy, value = get_policy_and_value(state, accrued_reward)
            action = self.np_generator.choice(self.num_actions, p=policy)
            next_state, reward, terminated, truncated, info = self.env.step(action)
            reward = np.array(reward)

            transition = Transition(
                state=state,
                accrued_reward=accrued_reward,
                reward=reward,
                value=value,
                policy=policy,
                terminated=terminated,
                truncated=truncated
            )
            transitions.append(transition)

            state = next_state
            accrued_reward = accrued_reward + (self.gamma ** timestep) * reward
            timestep += 1

            if terminated:
                break
            elif truncated:
                transitions[-1].value = self._bootstrap(transitions[-1].reward,
                                                        state,
                                                        accrued_reward)
                break
        return transitions, accrued_reward

    def _calc_results(self, total_returns: Sequence[Vector]) -> RolloutResults:
        """Log the results of the evaluation."""
        total_returns = np.array(total_returns)
        eu = self.u_func.from_returns(total_returns)
        neu = self.u_func.normalise_utility(eu)
        results = RolloutResults(
            chkpt=self.checkpointer.curr_chkpt,
            num_samples=len(total_returns),
            eu=float(eu),
            neu=float(neu)
        )
        return results

    def collect_episodes(self) -> RolloutResults:
        """Collect episodes using MCTS."""
        self.model.eval()  # Set the model to evaluation mode.
        total_returns = []

        with torch.no_grad():
            for i in range(1, self.num_episodes + 1):
                episode_transitions, total_return = self._collect_episode(get_policy_and_value=self.mcts_policy)
                self.buffer.add(episode_transitions)
                total_returns.append(total_return)

        self.buffer.save_to_tensor_dataset(self.checkpointer.curr_chkpt)
        self.buffer.clear()
        results = self._calc_results(total_returns)
        return results

    def eval(self, eval_episodes: int = 30, policy_type: str = 'greedy') -> RolloutResults:
        """Evaluate the agent."""
        self.model.eval()  # Set the model to evaluation mode.
        total_returns = []

        if policy_type == 'greedy':
            get_policy_and_value = self.greedy_prior_policy
        elif policy_type == 'prior':
            get_policy_and_value = self.prior_policy
        elif policy_type == 'mcts':
            get_policy_and_value = self.mcts_policy
        else:
            raise ValueError(f"Unknown policy type: {policy_type}")

        with torch.no_grad():
            for i in range(1, eval_episodes + 1):
                episode_transitions, total_return = self._collect_episode(get_policy_and_value=get_policy_and_value)
                total_returns.append(total_return)

        results = self._calc_results(total_returns)
        return results
