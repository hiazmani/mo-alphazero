from __future__ import annotations
import numpy as np

from typing import Optional, Dict
from mo_alphazero.trees.node import Node
from mo_alphazero.utils.custom_types import Action, Vector


class VecNode(Node):
    """A vector-valued node."""

    def __init__(
            self,
            parent_action: Action,
            accrued_reward: Vector,
            value: Vector,
            children_prior_logits: np.ndarray,
            valid_actions: np.ndarray,
            parent: Optional[VecNode],
            node_type: str = 'decision',
            num_objectives: int = 2,
            gamma: float = 1.0
    ):
        """Initialize a node."""
        super().__init__(
            parent_action=parent_action,
            accrued_reward=accrued_reward,
            value=value,
            children_prior_logits=children_prior_logits,
            valid_actions=valid_actions,
            parent=parent,
            node_type=node_type,
            num_objectives=num_objectives,
            gamma=gamma
        )

        self.children: Dict[Action, VecNode] = {}
        self.children_values = np.full((self.num_children, num_objectives), self.value)

    def expand(
            self,
            action: Action,
            reward: Vector,
            value: Vector,
            children_prior_logits: np.ndarray,
            valid_actions: np.ndarray,
            node_type: str = 'decision',
    ) -> VecNode:
        """Add a child to the node."""
        assert value.shape == (self.num_objectives,), "Value must be a vector."

        child_accrued_reward = self.accrued_reward + reward * (self.gamma ** self.depth)
        self.children[action] = VecNode(
            parent_action=action,
            accrued_reward=child_accrued_reward,
            value=value,
            children_prior_logits=children_prior_logits,
            valid_actions=valid_actions,
            parent=self,
            node_type=node_type,
            num_objectives=self.num_objectives,
            gamma=self.gamma
        )
        self.children_rewards[action] = reward
        return self.children[action]

    def compute_total_q_values(self) -> np.ndarray:
        """Compute the total Q-values of the node."""
        return self.children_values
