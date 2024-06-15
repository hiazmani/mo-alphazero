import math
import torch
import numpy as np

from copy import deepcopy
from typing import Any
from torch.nn import functional as F

from mo_alphazero.utils.functions import softmax
from mo_alphazero.utils.custom_types import (
    State,
    Action,
    Vector,
    Policy,
    PolicyOutput,
)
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
            max_num_considered_actions: int = 16,
            gumbel_scale: float = 1.0,
            c_visit: float = 50.0,
            c_scale: float = 0.1,
            **kwargs: Any,
    ):
        """Initialise the multi-objective AlphaZero agent."""
        super().__init__(**kwargs)

        # Initialise MO Gumbel-AlphaZero variables.
        self._select_action = self._deterministic_action_selection
        self.max_num_considered_actions = max_num_considered_actions
        self.gumbel_scale = gumbel_scale
        self.c_visit = c_visit
        self.c_scale = c_scale

    def config(self) -> dict:
        """Get the config of the algorithm."""
        config = super().config()
        return {
            **config,
            "max_num_considered_actions": self.max_num_considered_actions,
            "gumbel_scale": self.gumbel_scale,
            "c_visit": self.c_visit,
            "c_scale": self.c_scale,
        }

    def _policy_loss(
            self,
            target_policies: torch.Tensor,
            pred_policies: torch.Tensor,
            pred_log_policies: torch.Tensor
    ) -> torch.Tensor:
        """Compute the policy loss for GumbelZero."""
        return F.kl_div(pred_log_policies, target_policies, reduction="batchmean")

    def _improved_policy(self, node: Node) -> Policy:
        """Compute an improved policy."""
        x = node.children_prior_logits + self._sigma(node, self.calc_q_utilities(node))
        return softmax(x)

    def _node_policy(self, node: Node) -> Policy:
        """Compute the policy of the node."""
        return self._improved_policy(node)

    def _deterministic_action_selection(self, current_node: Node) -> Action:
        """Select an action deterministically at non-root nodes.

        Intuitively, we select the action that results in the minimum MSE between the produced normalised visit counts
        and the improved policy probs.
        """
        policy = self._node_policy(current_node)
        visits = current_node.children_visits
        return np.argmax(policy - visits / (1 + np.sum(visits)))

    def _sigma(self, current_node: Node, q_values: Vector) -> Vector:
        """A monotonically increasing transformation of the Q-values."""
        return (self.c_visit + max(current_node.children_visits)) * self.c_scale * q_values

    def _get_top_m(
            self,
            state: State,
            accrued_reward: Vector,
            action_mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Perform the Gumbel top-k trick to sample from a categorical distribution."""
        gumbel_sample = self.np_generator.gumbel(loc=0.0, scale=self.gumbel_scale, size=(self.num_actions,))
        logits, _ = self.get_logits_and_value(state, accrued_reward)
        noisy_logits = logits + gumbel_sample
        masked_noisy_logits = np.where(action_mask, noisy_logits, -np.inf)
        m = min(self.max_num_considered_actions, np.sum(action_mask))
        top_m = np.argsort(masked_noisy_logits)[::-1][:m]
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

    def search_policy(self, state: State, accrued_reward: Vector, action_mask: np.ndarray) -> PolicyOutput:
        """Perform Gumbel-AlphaZero type search to get the policy."""
        self._instantiate_tree_from_root(state, accrued_reward, action_mask)

        remaining_actions, logits, gumbel_vars = self._get_top_m(state, accrued_reward, action_mask)
        visits_top_m = self.num_rollouts / math.log2(len(remaining_actions))

        while len(remaining_actions) > 1:
            visits_per_action = max(1, math.floor(visits_top_m * (1 / len(remaining_actions))))
            for root_action in remaining_actions:
                for i in range(visits_per_action):
                    self.mcts_env = deepcopy(self.env)
                    current_node = self.tree.root
                    current_node, selection_output = self._select(current_node, root_action=root_action)
                    if selection_output.should_expand:
                        current_node = self._expand(current_node, selection_output)
                    self._backup(current_node)

            scores = self._score_considered(remaining_actions, logits, gumbel_vars)
            action_ranking = remaining_actions[np.argsort(scores)]
            action_split = len(remaining_actions) // 2
            remaining_actions = action_ranking[action_split:]

        assert remaining_actions.size == 1  # Ensure that only one action remains.

        policy = self._improved_policy(self.tree.root)
        policy_out = PolicyOutput(
            action=remaining_actions[0],
            policy=policy,
            value=self.tree.root.value
        )
        return policy_out
