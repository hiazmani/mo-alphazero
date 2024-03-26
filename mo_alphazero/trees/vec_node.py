from __future__ import annotations
import torch
import numpy as np

from typing import Optional, Dict
from mo_alphazero.trees.node import Node
from mo_alphazero.utils.custom_types import Action, Vector


class VecNode(Node):
    """A vector-valued node."""

    def __init__(
            self,
            parent_action: Action,
            state_emb: torch.Tensor,
            accrued_reward: Vector,
            value: Vector,
            children_prior_logits: np.ndarray,
            valid_actions: np.ndarray,
            parent: Optional[VecNode] = None,
            num_objectives: int = 2,
            gamma: float = 1.0
    ):
        """Initialize a node."""
        super(VecNode, self).__init__(
            parent_action=parent_action,
            state_emb=state_emb,
            accrued_reward=accrued_reward,
            value=value,
            children_prior_logits=children_prior_logits,
            valid_actions=valid_actions,
            parent=parent,
            num_objectives=num_objectives,
            gamma=gamma
        )

        self.parent = parent
        self.children: Dict[Action, VecNode] = {}
        self.children_values = np.full((self.num_children, num_objectives), self.value)

    def expand(
            self,
            action: Action,
            next_state_emb: torch.Tensor,
            reward: Vector,
            value: Vector,
            children_prior_logits: np.ndarray,
            valid_actions: np.ndarray
    ) -> VecNode:
        """Add a child to the node."""
        child_accrued_reward = self.accrued_reward + reward * (self.gamma ** self.depth)
        self.children[action] = VecNode(
            parent_action=action,
            state_emb=next_state_emb,
            accrued_reward=child_accrued_reward,
            value=value,
            children_prior_logits=children_prior_logits,
            valid_actions=valid_actions,
            parent=self,
            num_objectives=self.num_objectives,
            gamma=self.gamma
        )
        self.children_rewards[action] = reward
        return self.children[action]

    def compute_q_values(self) -> np.ndarray:
        """Compute the Q-values of the node."""
        return self.children_rewards + self.gamma * self.children_values

    def compute_total_q_values(self) -> np.ndarray:
        """Compute the total Q-values of the node."""
        return self.accrued_reward + self.gamma * self.compute_q_values()
