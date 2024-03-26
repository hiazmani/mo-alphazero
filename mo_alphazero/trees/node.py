from __future__ import annotations
import torch
import numpy as np
from typing import Optional, Any, Dict
from mo_alphazero.utils.custom_types import Action, Vector


class Node:
    """A node in a search tree."""

    def __init__(
            self,
            parent_action: Action,
            state_emb: torch.Tensor,
            accrued_reward: Vector,
            value: Any,
            children_prior_logits: np.ndarray,
            valid_actions: np.ndarray,
            parent: Optional[Node] = None,
            num_objectives: int = 2,
            gamma: float = 1.0
    ):
        """Initialize a node."""
        # Set node attributes.
        self.parent_action = parent_action
        self.state_emb = state_emb
        self.accrued_reward = accrued_reward
        self.value = value
        self.children_prior_logits = children_prior_logits
        self.valid_actions = valid_actions
        self.parent = parent
        self.num_objectives = num_objectives
        self.depth = 0 if parent is None else parent.depth + 1
        self.gamma = gamma

        # Set node properties.
        self.num_children = len(valid_actions)
        self.children: Dict[Action, Node] = {}
        self.children_visits = np.zeros(self.num_children)
        self.children_rewards = np.zeros((self.num_children, num_objectives))
        self.children_values = np.zeros(self.num_children)

    def __repr__(self) -> str:
        node_str = f"Node("
        node_str += f"accrued_reward={self.accrued_reward},  "
        node_str += f"depth={self.depth},  "
        node_str += ")"
        return node_str

    def expand(
            self,
            action: Action,
            next_state_emb: torch.Tensor,
            reward: Vector,
            value: Any,
            children_prior_logits: np.ndarray,
            valid_actions: np.ndarray
    ) -> Node:
        """Add a child to the node."""
        raise NotImplementedError

    def compute_q_values(self) -> np.ndarray:
        """Compute the Q-values of the node."""
        raise NotImplementedError
