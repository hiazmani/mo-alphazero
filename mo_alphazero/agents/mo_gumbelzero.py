import math
import gymnasium as gym
import numpy as np

from copy import deepcopy
from typing import Optional
from omegaconf import DictConfig

from mo_alphazero.utils.custom_types import (
    State,
    Action,
    Vector,
    Policy,
    PolicyOutput,
)
from mo_alphazero.utility.utility_function import UtilityFunction
from mo_alphazero.trees.tree import Node
from mo_alphazero.agents.agent import Agent

"""
WARNING: This code relies critically on deepcopy to make an exact copy of the environment at its current state. However,
the gymnasium environments use EZPickle which directly conflicts with this purpose. To avoid this, remove the EZPickle 
inheritance.
"""


class MOGumbelZero(Agent):
    """A multi-objective Gumbel-AlphaZero agent that can be used with any of the critic implementations."""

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
            device: str = "cpu",
            seed: int = 42,
            checkpoint_dir: str = "checkpoints",
            buffer_dir: str = "replay_buffers",
            agent_type: str = "mo_gumbel",
            exp_id: Optional[str] = None,
    ):
        """Initialise the multi-objective AlphaZero agent."""
        super(MOGumbelZero, self).__init__(
            env=env,
            num_objectives=num_objectives,
            gamma=gamma,
            u_func=u_func,
            network_config=network_config,
            buffer_config=buffer_config,
            num_episodes=num_episodes,
            num_rollouts=num_rollouts,
            q_transform=q_transform,
            add_dirichlet_noise=add_dirichlet_noise,
            dirichlet_weight=dirichlet_weight,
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

        # Initialise MO Gumbel-AlphaZero variables.
        self._select_action = self._deterministic_action_selection
        self.max_num_considered_actions = max(self.num_actions, max_num_considered_actions)
        self.gumbel_scale = gumbel_scale
        self.c_visit = c_visit
        self.c_scale = c_scale

    def config(self) -> dict:
        """Get the config of the algorithm."""
        config = super(MOGumbelZero, self).config()
        return {
            **config,
            "max_num_considered_actions": self.max_num_considered_actions,
            "gumbel_scale": self.gumbel_scale,
            "c_visit": self.c_visit,
            "c_scale": self.c_scale,
        }

    def _improved_policy(self, node: Node) -> Policy:
        """Compute an improved policy."""
        x = node.children_prior_logits + self._sigma(node, self.calc_q_utilities(node))
        unnormalized = np.exp(x - np.max(x))
        return unnormalized / np.sum(unnormalized)

    def _deterministic_action_selection(self, current_node: Node) -> Action:
        """Select an action deterministically at non-root nodes."""
        policy = self._improved_policy(current_node)
        visits = current_node.children_visits
        return np.argmax(policy - visits / (1 + np.sum(visits)))

    def _sigma(self, current_node: Node, q_values: Vector) -> Vector:
        """A monotonically increasing transformation of the Q-values."""
        return (self.c_visit + max(current_node.children_visits)) * self.c_scale * q_values

    def _get_top_m(self, state: State, accrued_reward: Vector) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Perform the Gumbel top-k trick to sample from a categorical distribution."""
        gumbel_sample = self.np_generator.gumbel(loc=0.0, scale=self.gumbel_scale, size=(self.num_actions,))
        logits, _ = self.get_logits_and_value(state, accrued_reward)
        noisy_logits = logits + gumbel_sample
        top_m = np.argsort(noisy_logits)[::-1][:self.max_num_considered_actions]
        return top_m, logits, gumbel_sample

    def _score_considered(
            self,
            remaining_actions: np.ndarray,
            logits: np.ndarray,
            gumbel_vars: np.ndarray,
    ) -> np.ndarray:
        """Score the remaining actions for sequential halving."""
        root_node = self.tree.root
        top_m_q_values = self.calc_q_utilities(root_node)[remaining_actions]
        scores = gumbel_vars[remaining_actions] + logits[remaining_actions] + self._sigma(root_node, top_m_q_values)
        return scores

    def search_policy(self, state: State, accrued_reward: Vector) -> PolicyOutput:
        """Perform Gumbel-AlphaZero type search to get the policy."""
        self._instantiate_tree_from_root(state, accrued_reward)

        remaining_actions, logits, gumbel_vars = self._get_top_m(state, accrued_reward)
        visits_top_m = self.num_rollouts / math.log2(self.max_num_considered_actions)

        while len(remaining_actions) > 1:
            visits_per_action = math.floor(visits_top_m * (1 / len(remaining_actions)))
            for root_action in remaining_actions:
                for i in range(visits_per_action):
                    self.mcts_env = deepcopy(self.env)
                    current_node = self.tree.root
                    current_node, action, next_state, reward, terminated, truncated, to_expand = self._select(
                        current_node,
                        root_action=root_action
                    )
                    if to_expand:
                        current_node = self._expand(current_node, action, next_state, reward, terminated, truncated)
                    self._backup(current_node)

            scores = self._score_considered(remaining_actions, logits, gumbel_vars)
            action_ranking = remaining_actions[np.argsort(scores)]
            remaining_actions = np.split(action_ranking, 2)[1]

        assert remaining_actions.size == 1  # Ensure that only one action remains.

        policy = self._improved_policy(self.tree.root)
        policy_out = PolicyOutput(
            action=remaining_actions[0],
            policy=policy,
            value=self.tree.root.value
        )
        return policy_out
