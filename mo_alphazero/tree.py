from __future__ import annotations
import torch
import numpy as np
from typing import Dict, Optional
from mo_alphazero.custom_types import Action, Vector, Policy


class Node:
    """A node in a search tree."""

    def __init__(self,
                 parent_action: Action,
                 state_emb: torch.Tensor,
                 accrued_reward: Vector,
                 value: Vector,
                 children_prior_logits: np.ndarray,
                 valid_actions: np.ndarray,
                 parent: Optional[Node] = None,
                 num_objectives: int = 2,
                 gamma: float = 1.0):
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
        self.children_values = np.zeros((self.num_children, num_objectives))

    def __repr__(self) -> str:
        node_str = f"Node(value={self.value},  "
        node_str += f"accrued_reward={self.accrued_reward},  "
        node_str += f"children_visits={self.children_visits.tolist()},  "
        node_str += f"children_values={self.children_values.tolist()})"
        return node_str

    def expand(self,
               action: Action,
               next_state_emb: torch.Tensor,
               reward: Vector,
               value: Vector,
               children_prior_logits: np.ndarray,
               valid_actions: np.ndarray) -> Node:
        """Add a child to the node."""
        child_accrued_reward = self.accrued_reward + reward * (self.gamma ** self.depth)
        self.children[action] = Node(parent_action=action,
                                     state_emb=next_state_emb,
                                     accrued_reward=child_accrued_reward,
                                     value=value,
                                     children_prior_logits=children_prior_logits,
                                     valid_actions=valid_actions,
                                     parent=self,
                                     num_objectives=self.num_objectives,
                                     gamma=self.gamma)
        self.children_rewards[action] = reward
        return self.children[action]

    def compute_q_values(self) -> np.ndarray:
        """Compute the Q-values of the node."""
        return self.children_rewards + self.gamma * self.children_values

    def compute_total_q_values(self) -> np.ndarray:
        """Compute the total Q-values of the node."""
        future_reward = (self.gamma ** self.depth) * self.compute_q_values()
        return self.accrued_reward + future_reward


class Tree:
    """A search tree to be used in AlphaZero.

    A search tree is composed of nodes which are connected by edges that represent "reachability" between states.
    """

    def __init__(
            self,
            root_state_emb: torch.Tensor,
            root_accrued_reward: Vector,
            root_value: Vector,
            root_children_prior_logits: np.ndarray,
            root_valid_actions: np.ndarray,
            gamma: float,
            num_objectives: int,
            temp: float,
    ):
        """Initialize a search tree."""
        self.temp = temp
        self.root = Node(parent_action=-1,
                         state_emb=root_state_emb,
                         accrued_reward=root_accrued_reward,
                         value=root_value,
                         children_prior_logits=root_children_prior_logits,
                         valid_actions=root_valid_actions,
                         parent=None,
                         num_objectives=num_objectives,
                         gamma=gamma)

    def __repr__(self) -> str:
        return f"Tree(depth={self.tree_depth()})"

    def _tree_depth(self, node: Node) -> int:
        """Return the depth of the tree by recursively traversing the tree."""
        if len(node.children) == 0:
            return 1
        else:
            return 1 + max(self._tree_depth(child) for child in node.children.values())

    def tree_depth(self) -> int:
        """Return the depth of the tree by recursively traversing the tree."""
        return self._tree_depth(self.root)

    def advance(self, action: Action) -> Node:  # TODO: Update accrued reward.
        """Advance the tree by one step."""
        if action in self.root.children:
            self.root = self.root.children[action]
        else:
            raise ValueError(f"Action {action} not in root children {self.root.children.keys()}")
        return self.root

    def compute_policy(self) -> Policy:
        """Compute the policy of the root node."""
        scaled_children_visits = self.root.children_visits ** (1 / self.temp)
        return scaled_children_visits / np.sum(scaled_children_visits)

    def return_results(self) -> tuple[Policy, Vector]:
        """Compute the policy and value of the root node."""
        return self.compute_policy(), self.root.value
