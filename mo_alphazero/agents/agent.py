import torch
import uuid
import gymnasium as gym
import numpy as np
import torch.nn as nn

from typing import Optional, Sequence, Iterator, Any, Callable
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import Dataset, TensorDataset, DataLoader

from mo_alphazero.utils.functions import softmax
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
    PolicyOutput,
    SelectionOutput,
)
from mo_alphazero.experiments.checkpointer import Checkpointer
from mo_alphazero.data.replay_buffer import ReplayBuffer
from mo_alphazero.utility.utility_function import UtilityFunction
from mo_alphazero.trees.tree import Tree, Node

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
            buffer_config: DictConfig,
            num_episodes: int = 50,
            num_rollouts: int = 1000,
            q_transform: str = "identity",
            add_dirichlet_noise: bool = True,
            dirichlet_weight: float = 2.5,
            temp: float = 1.0,
            percentile: float = 0.75,
            epochs: int = 2,
            batch_size: int = 32,
            device: str = "cpu",
            seed: int = 42,
            checkpoint_dir: str = "checkpoints",
            buffer_dir: str = "replay_buffers",
            exp_id: Optional[str] = None,
            **kwargs: Any,
    ):
        self.env = env
        self.num_objectives = num_objectives
        self.gamma = gamma
        self.u_func = u_func
        self.buffer_config = buffer_config
        self.num_episodes = num_episodes
        self.num_rollouts = num_rollouts
        self.q_transform = q_transform
        self.add_dirichlet_noise = add_dirichlet_noise
        self.dirichlet_weight = dirichlet_weight
        self.temp = temp
        self.percentile = percentile
        self.epochs = epochs
        self.batch_size = batch_size
        self.device = device
        self.seed = seed
        self.chkpt_dir = checkpoint_dir
        self.buffer_dir = buffer_dir
        self.agent_type = None  # Should be overwritten by the subclass.
        self.exp_id = exp_id if exp_id is not None else str(uuid.uuid4())

        # Set the random number generators.
        self.np_generator = np.random.default_rng(self.seed)
        self.torch_generator = torch.Generator()
        self.torch_generator.manual_seed(self.seed)

        # Extract environment properties.
        assert isinstance(env.observation_space, gym.spaces.Box)
        assert isinstance(env.action_space, gym.spaces.Discrete)
        self.obs_dim = np.prod(env.observation_space.shape)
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

        # Initialise agent components.
        self.calc_q_utilities = self._init_q_transform()
        self.train_epoch = 0
        self.mcts_env = None
        self.tree = None
        self.model = None

    def config(self) -> dict:
        """Get the config of the algorithm."""
        u_config = self.u_func.config()
        buffer_config = OmegaConf.to_container(self.buffer_config, resolve=True)
        exp_config = {
            'num_objectives': self.num_objectives,
            'gamma': self.gamma,
            'num_episodes': self.num_episodes,
            'num_rollouts': self.num_rollouts,
            'q_transform': self.q_transform,
            'add_dirichlet_noise': self.add_dirichlet_noise,
            'dirichlet_weight': self.dirichlet_weight,
            'temp': self.temp,
            'percentile': self.percentile,
            'epochs': self.epochs,
            'batch_size': self.batch_size,
            'device': self.device,
            'seed': self.seed,
            'checkpoint_dir': self.chkpt_dir,
            'buffer_dir': self.buffer_dir,
            'agent_type': self.agent_type,
            'exp_id': self.exp_id,
        }
        return {**exp_config, **u_config, **buffer_config}

    @staticmethod
    def _compute_grad_norm(parameters: Iterator[nn.Parameter]) -> float:
        """Compute the gradient norm of the model parameters."""
        total_norm = 0
        for p in parameters:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
        return total_norm ** (1. / 2)

    def load_checkpoint(self, checkpoint_id: Optional[int] = None):
        """Load the last checkpoint."""
        raise NotImplementedError

    def save_checkpoint(self):
        """Save the current checkpoint."""
        raise NotImplementedError

    def _policy_loss(
            self,
            target_policies: torch.Tensor,
            pred_policies: torch.Tensor,
            pred_log_policies: torch.Tensor
    ) -> torch.Tensor:
        raise NotImplementedError

    def scalar_values(self, values: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _ranked_reward(self, dataset: Dataset) -> Dataset:
        """Implement ranked reward to score returns according to historical performance."""
        states, accrued_rewards, policies, values = next(iter(DataLoader(dataset=dataset, batch_size=len(dataset))))
        utilities = self.scalar_values(values)
        threshold = torch.quantile(utilities, self.percentile)
        max_u = torch.max(utilities)
        ranked_utilities = torch.ones(utilities.shape, dtype=torch.float32)
        if not torch.allclose(utilities - max_u, torch.zeros(utilities.shape)):  # If not all values are the same.
            sampled = torch.bernoulli(torch.full(utilities.shape, 0.5), generator=self.torch_generator)
            neg_idcs = torch.logical_or(utilities < threshold, torch.logical_and(utilities == threshold, sampled))
            ranked_utilities[neg_idcs] = -1

        augmented_dataset = TensorDataset(states, accrued_rewards, policies, values, ranked_utilities)
        return augmented_dataset

    def train(self, dataset: Optional[Dataset] = None) -> list[TrainResults]:
        raise NotImplementedError

    def _init_q_transform(self) -> Callable[[Node], np.ndarray]:
        """Initialise the Q-value transformation function."""
        if self.q_transform == "identity":
            return lambda node: self._raw_utilities(node.compute_total_q_values(), normalise=False)
        elif self.q_transform == "normalised":
            return lambda node: self._raw_utilities(node.compute_total_q_values(), normalise=True)
        elif self.q_transform == "muzero":
            return self._muzero_q_utilities
        elif self.q_transform == "gumbel":
            return self._gumbel_q_utilities
        else:
            raise ValueError(f"Unknown q_transform: {self.q_transform}")

    def _raw_utilities(self, x: np.ndarray, normalise: bool = False) -> np.ndarray:
        """Compute the raw utilities."""
        raise NotImplementedError

    def _muzero_q_utilities(self, current_node: Node) -> np.ndarray:
        """Compute the Q-values using the Muzero transformation. This mimics the implementation in MCTX."""
        visit_counts = current_node.children_visits
        q_utilities = self._raw_utilities(current_node.compute_total_q_values(), normalise=False)
        node_utility = self._raw_utilities(current_node.value, normalise=False)
        safe_q_utilities = np.where(visit_counts > 0, q_utilities, node_utility)
        min_value = np.minimum(node_utility, np.min(safe_q_utilities))
        max_value = np.maximum(node_utility, np.max(safe_q_utilities))
        completed_by_min = np.where(visit_counts > 0, q_utilities, min_value)
        normalized = (completed_by_min - min_value) / np.maximum(max_value - min_value, 1e-8)
        return normalized

    def _gumbel_q_utilities(self, node: Node) -> Vector:
        """Compute the Q-values using the Gumbel Q-transformation. This is also based on the implementation of MCTX."""
        q_utilities = self._raw_utilities(node.compute_total_q_values(), normalise=False)
        prior_probs = softmax(node.children_prior_logits)
        visit_counts = node.children_visits
        sum_visit_counts = sum(visit_counts)
        prior_probs = np.maximum(np.finfo(prior_probs.dtype).tiny, prior_probs)
        raw_utility = self._raw_utilities(node.raw_value, normalise=False)

        visited = visit_counts > 0
        sum_probs = np.sum(prior_probs[visited])
        weighted_q = np.sum(prior_probs[visited] * q_utilities[visited] / sum_probs)
        v_mix = (raw_utility + sum_visit_counts * weighted_q) / (1 + sum_visit_counts)
        return np.where(node.children_visits > 0, q_utilities, v_mix)

    def get_logits_and_value(
            self,
            state: State,
            accrued_reward: Vector,
            device: Optional[str] = None,
    ) -> tuple[Vector, Vector]:
        raise NotImplementedError

    def policy_value(self) -> np.ndarray:
        """Compute the value of the current policy."""
        with torch.no_grad():
            state, accrued_reward, _ = self._reset_env()
            _, value = self.get_logits_and_value(state, accrued_reward, device=self.device)
        return value

    def prior_policy(self, state: State, accrued_reward: Vector) -> PolicyOutput:
        """Compute the policy and value using the model."""
        logits, value = self.get_logits_and_value(state, accrued_reward)
        policy = softmax(logits)
        policy_out = PolicyOutput(
            action=self.np_generator.choice(self.num_actions, p=policy),
            policy=policy,
            value=value
        )
        return policy_out

    def prior_greedy_policy(self, state: State, accrued_reward: Vector) -> PolicyOutput:
        prior_policy_out = self.prior_policy(state, accrued_reward)
        action = np.argmax(prior_policy_out.policy)
        greedy_policy = np.zeros(self.num_actions)
        greedy_policy[action] = 1
        policy_out = PolicyOutput(
            action=action,
            policy=greedy_policy,
            value=prior_policy_out.value
        )
        return policy_out

    def _select_action(self, node: Node) -> Action:
        raise NotImplementedError

    def _add_dirichlet_noise(self, prior_logits: Policy) -> Policy:
        dirichlet_noise = self.np_generator.dirichlet(self.dirichlet_weight * np.ones(self.num_actions))
        prior_logits = (1 - self.dirichlet_weight) * prior_logits + self.dirichlet_weight * dirichlet_noise
        return prior_logits

    def _init_root_node(
            self,
            accrued_reward: Vector,
            value: Vector,
            prior_logits: Policy,
            root_valid_actions: np.ndarray
    ) -> Node:
        raise NotImplementedError

    def _instantiate_tree_from_root(self, root_state: State, accrued_reward: Vector):
        """Initializes tree state at search root."""
        prior_logits, value = self.get_logits_and_value(root_state, accrued_reward)
        root_valid_actions = np.ones(self.num_actions, dtype=bool)

        if self.add_dirichlet_noise:
            self._add_dirichlet_noise(prior_logits)

        root_node = self._init_root_node(
            accrued_reward=accrued_reward,
            value=value,
            prior_logits=prior_logits,
            root_valid_actions=root_valid_actions
        )
        self.tree = Tree(
            root=root_node,
            temp=self.temp,
        )

    def _terminal_node_value(self, total_reward: Vector) -> Vector:
        """Compute the value of a terminal node."""
        raise NotImplementedError

    def _select(self, current_node: Node, root_action: Optional[Action] = None) -> tuple[Node, SelectionOutput]:
        """Perform the selection step of AlphaZero. This uses an action-selection mechanism, usually UCB."""
        should_expand = True
        action = root_action or self._select_action(current_node)
        while 1:
            next_state, reward, terminated, truncated, info = self.mcts_env.step(action)
            if action in current_node.children:
                current_node = current_node.children[action]
            else:
                break
            if terminated or truncated:  # Only reached if the node is already expanded and the episode is finished.
                should_expand = False
                break
            action = self._select_action(current_node)
        selection_output = SelectionOutput(
            action=action,
            next_state=next_state,
            reward=reward,
            done=terminated or truncated,
            should_expand=should_expand
        )
        return current_node, selection_output

    def _get_valid_actions(self, state: State) -> np.ndarray:
        """Get the valid actions in the current state."""
        try:
            valid_actions = self.mcts_env._legal_moves()  # Use the environment method if available.
            return valid_actions
        except AttributeError:
            return np.ones(self.num_actions, dtype=bool)  # Assume all actions are valid.

    def _expand(self, current_node: Node, selection_output: SelectionOutput) -> Node:
        """Perform the expansion step of AlphaZero."""
        accrued_reward = current_node.accrued_reward + selection_output.reward * (self.gamma ** current_node.depth)
        if selection_output.done:
            prior_logits = np.zeros(self.num_actions)
            value = self._terminal_node_value(accrued_reward)
        else:
            prior_logits, value = self.get_logits_and_value(selection_output.next_state, accrued_reward)

        valid_actions = self._get_valid_actions(selection_output.next_state)
        current_node = current_node.expand(
            action=selection_output.action,
            reward=selection_output.reward,
            value=value,
            children_prior_logits=prior_logits,
            valid_actions=valid_actions,
            node_type='decision'
        )
        return current_node

    def _backup(self, current_node: Node):
        """Perform the backup step of AlphaZero. This mimics the backup as implemented in MCTX."""
        total_ret = current_node.value
        while current_node.parent is not None:
            parent_node = current_node.parent  # Parent node.
            parent_action = current_node.parent_action  # Parent action.
            parent_node.children_visits[parent_action] += 1  # Update visits.
            parent_visits = np.sum(parent_node.children_visits)  # Number of total visits to the parent node.
            parent_node.children_values[parent_action] = current_node.value  # Update the value of the child node.
            parent_node.value = parent_node.value + (total_ret - parent_node.value) / parent_visits  # Parent update.
            current_node = parent_node  # Update node.

    def search_policy(self, state: State, accrued_reward: Vector) -> PolicyOutput:
        raise NotImplementedError

    def finetune_policy(self, state: State, accrued_reward: Vector) -> PolicyOutput:
        raise NotImplementedError

    def _reset_env(self) -> tuple[State, Vector, int]:
        """Reset the environment and return the initial state."""
        state, _ = self.env.reset()
        accrued_reward = np.zeros(self.num_objectives)
        return state, accrued_reward, 0

    def _collect_episode(self, search_policy: PolicyFunc) -> tuple[Episode, Vector]:
        transitions = []
        state, accrued_reward, timestep = self._reset_env()

        while 1:
            policy_out = search_policy(state, accrued_reward)
            next_state, reward, terminated, truncated, info = self.env.step(policy_out.action)
            reward = np.array(reward)

            transition = Transition(
                state=state,
                accrued_reward=accrued_reward,
                reward=reward,
                value=policy_out.value,
                policy=policy_out.policy,
                terminated=terminated,
                truncated=truncated
            )
            transitions.append(transition)

            state = next_state
            accrued_reward = accrued_reward + (self.gamma ** timestep) * reward
            timestep += 1

            if terminated or truncated:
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

    def _add_to_buffer(self, episode: Episode, total_return: Vector):
        raise NotImplementedError

    def collect_episodes(
            self,
            policy_type: str = 'mcts',
            save_episodes: bool = True,
            num_episodes: Optional[int] = None
    ) -> RolloutResults:
        """Collect episodes using MCTS."""
        self.model.eval()  # Set the model to evaluation mode.
        total_returns = []
        num_episodes = num_episodes or self.num_episodes

        if policy_type == 'greedy':
            policy = self.prior_greedy_policy
        elif policy_type == 'prior':
            policy = self.prior_policy
        elif policy_type == 'mcts':
            policy = self.search_policy
        elif policy_type == 'finetune':
            policy = self.finetune_policy
        else:
            raise ValueError(f"Unknown policy type: {policy_type}")

        with torch.no_grad():
            for i in range(1, num_episodes + 1):
                episode_transitions, total_return = self._collect_episode(search_policy=policy)
                self._add_to_buffer(episode_transitions, total_return)
                total_returns.append(total_return)

        if save_episodes:
            self.buffer.save_to_tensor_dataset(self.checkpointer.curr_chkpt)

        self.buffer.clear()
        results = self._calc_results(total_returns)
        return results

    def eval(self, policy_type: str = 'greedy', eval_episodes: int = 30) -> RolloutResults:
        """Evaluate the agent."""
        return self.collect_episodes(policy_type=policy_type, num_episodes=eval_episodes, save_episodes=False)
