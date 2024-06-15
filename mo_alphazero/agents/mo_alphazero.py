import torch
import numpy as np

from copy import deepcopy
from typing import Any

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


class MOAlphaZero(Agent):
    """A multi-objective AlphaZero agent that can be used with any of the critic implementations."""

    def __init__(
            self,
            puct_coef: float = 3.0,
            **kwargs: Any,
    ):
        """Initialise the multi-objective AlphaZero agent."""
        super().__init__(**kwargs)

        # Initialise MOAlphaZero variables.
        self._select_action = self._puct_action_selection
        self.puct_coef = puct_coef

    def config(self) -> dict:
        """Get the config of the algorithm."""
        config = super().config()
        return {
            **config,
            "puct_coef": self.puct_coef,
        }

    def _policy_loss(
            self,
            target_policies: torch.Tensor,
            pred_policies: torch.Tensor,
            pred_log_policies: torch.Tensor
    ) -> torch.Tensor:
        """Compute the policy loss for AlphaZero."""
        return -torch.mean(torch.sum(target_policies * pred_log_policies, dim=1))

    def _node_policy(self, node: Node) -> Policy:
        """Compute the policy of the node."""
        return softmax(node.children_prior_logits)

    def _puct_action_selection(self, current_node: Node) -> Action:
        """Compute the action according to the PUCT action selection mechanism.

        Note:
            See https://arxiv.org/pdf/1911.08265.pdf Appendix B Equation 2 for a different action selection method.
        """
        prior_probs = self._node_policy(current_node)
        visits = current_node.children_visits
        q_utilities = self.calc_q_utilities(current_node)
        values = q_utilities + self.puct_coef * prior_probs * np.sqrt(np.sum(visits)) / (1 + visits)
        values = np.where(current_node.valid_actions, values, -np.inf)
        return np.argmax(values)

    def search_policy(self, state: State, accrued_reward: Vector, action_mask: np.ndarray) -> PolicyOutput:
        """Perform AlphaZero type search to get the policy."""
        self._instantiate_tree_from_root(state, accrued_reward, action_mask)

        for rollout in range(self.num_rollouts):
            self.mcts_env = deepcopy(self.env)
            current_node = self.tree.root
            current_node, selection_output = self._select(current_node)
            if selection_output.should_expand:
                current_node = self._expand(current_node, selection_output)
            self._backup(current_node)

        policy, value = self.tree.return_results()
        policy_out = PolicyOutput(
            action=self.np_generator.choice(self.num_actions, p=policy),
            policy=policy,
            value=value
        )
        return policy_out
