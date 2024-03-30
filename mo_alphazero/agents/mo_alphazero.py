import gymnasium as gym
import numpy as np

from copy import deepcopy
from typing import Optional, Callable
from omegaconf import DictConfig

from mo_alphazero.utils.custom_types import (
    State,
    Action,
    Vector,
    Policy,
)
from mo_alphazero.utility.utility_function import UtilityFunction
from mo_alphazero.trees.tree import Tree, Node
from mo_alphazero.agents.agent import Agent

"""
WARNING: This code relies critically on deepcopy to make an exact copy of the environment at its current state. However,
the gymnasium environments use EZPickle which directly conflicts with this purpose. To avoid this, remove the EZPickle 
inheritance.
"""


class MOAlphaZero(Agent):
    """A multi-objective AlphaZero agent that can be used with any of the critic implementations."""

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
            q_transform: str = "identity",
            add_dirichlet_noise: bool = True,
            dirichlet_weight: float = 2.5,
            puct_coef: float = 3.0,
            temp: float = 1.0,
            batch_size: int = 32,
            epochs: int = 2,
            device: str = "cpu",
            seed: int = 42,
            checkpoint_dir: str = "checkpoints",
            buffer_dir: str = "replay_buffers",
            agent_type: str = "mo_az",
            exp_id: Optional[str] = None,
    ):
        """Initialise the multi-objective AlphaZero agent."""
        super(MOAlphaZero, self).__init__(
            env=env,
            num_objectives=num_objectives,
            gamma=gamma,
            u_func=u_func,
            network_config=network_config,
            buffer_config=buffer_config,
            num_episodes=num_episodes,
            num_rollouts=num_rollouts,
            add_dirichlet_noise=add_dirichlet_noise,
            dirichlet_weight=dirichlet_weight,
            epochs=epochs,
            batch_size=batch_size,
            device=device,
            seed=seed,
            checkpoint_dir=checkpoint_dir,
            buffer_dir=buffer_dir,
            agent_type=agent_type,
            exp_id=exp_id,
        )

        # Initialise MOAlphaZero variables.
        self.q_transform = q_transform
        self.puct_coef = puct_coef
        self.temp = temp

        # Initialise MCTS components.
        self.tree = None
        self.calc_q_utilities = self._init_q_transform()

    def _init_q_transform(self) -> Callable[[Node], np.ndarray]:
        """Initialise the Q-value transformation function."""
        if self.q_transform == "identity":
            return lambda x: self._calc_q_utilities(x, normalise=False)
        elif self.q_transform == "normalised":
            return lambda x: self._calc_q_utilities(x, normalise=True)
        elif self.q_transform == "muzero":
            return self._muzero_q_utilities
        else:
            raise ValueError(f"Unknown q_transform: {self.q_transform}")

    def config(self) -> dict:
        """Get the config of the algorithm."""
        config = super(MOAlphaZero, self).config()
        return {
            **config,
            "q_transform": self.q_transform,
            "puct_coef": self.puct_coef,
            "temp": self.temp,
        }

    def _calc_q_utilities(self, current_node: Node, normalise: bool = False) -> np.ndarray:
        raise NotImplementedError

    def _muzero_q_utilities(self, current_node: Node) -> np.ndarray:
        """Compute the Q-values using the Muzero transformation. This mimics the implementation in MCTX."""
        visit_counts = current_node.children_visits
        q_utilities = self._calc_q_utilities(current_node, normalise=False)
        node_utility = self.u_func(current_node.value, normalise=False)
        safe_q_utilities = np.where(visit_counts > 0, q_utilities, node_utility)
        min_value = np.minimum(node_utility, np.min(safe_q_utilities))
        max_value = np.maximum(node_utility, np.max(safe_q_utilities))
        completed_by_min = np.where(visit_counts > 0, q_utilities, min_value)
        normalized = (completed_by_min - min_value) / np.maximum(max_value - min_value, 1e-8)
        return normalized

    def _puct_action_selection(self, current_node: Node) -> Action:
        """Compute the action according to the PUCT action selection mechanism."""
        prior_probs = np.exp(current_node.children_prior_logits)
        prior_probs /= np.sum(prior_probs)
        visits = current_node.children_visits
        q_utilities = self.calc_q_utilities(current_node)
        values = q_utilities + self.puct_coef * prior_probs * np.sqrt(np.sum(visits)) / (1 + visits)
        return np.argmax(values)

    def _select(self, current_node: Node) -> tuple[Node, Action, State, Vector, bool, bool, bool]:
        """Perform the selection step of AlphaZero. This uses an action-selection mechanism, usually UCB."""
        to_expand = True
        while 1:
            action = self._puct_action_selection(current_node)
            next_state, reward, terminated, truncated, info = self.mcts_env.step(action)
            if action in current_node.children:
                current_node = current_node.children[action]
            else:
                break
            if terminated or truncated:  # Only reached if the node is already expanded and the episode is finished.
                to_expand = False
                break
        return current_node, action, next_state, reward, terminated, truncated, to_expand

    def _terminal_node_value(self, total_reward: Vector) -> Vector:
        """Compute the value of a terminal node."""
        raise NotImplementedError

    def _expand(
            self,
            current_node: Node,
            action: Action,
            next_state: State,
            reward: Vector,
            terminated: bool,
            truncated: bool
    ) -> Node:
        """Perform the expansion step of AlphaZero."""
        accrued_reward = current_node.accrued_reward + reward * (self.gamma ** current_node.depth)
        if terminated:
            prior_logits = np.zeros(self.num_actions)
            value = self._terminal_node_value(accrued_reward)
        else:
            prior_logits, value = self.get_logits_and_value(next_state, accrued_reward)

        valid_actions = np.ones(self.num_actions, dtype=bool)  # Assume all actions are valid.
        current_node = current_node.expand(
            action=action,
            reward=reward,
            value=value,
            children_prior_logits=prior_logits,
            valid_actions=valid_actions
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

    def mcts_policy(self, state: State, accrued_reward: Vector) -> tuple[Policy, Vector]:
        """Perform Monte Carlo Tree Search to get the policy."""
        self._instantiate_tree_from_root(state, accrued_reward)

        for rollout in range(self.num_rollouts):
            self.mcts_env = deepcopy(self.env)
            current_node = self.tree.root
            current_node, action, next_state, reward, terminated, truncated, to_expand = self._select(current_node)
            if to_expand:
                current_node = self._expand(current_node, action, next_state, reward, terminated, truncated)
            self._backup(current_node)
        return self.tree.return_results()
