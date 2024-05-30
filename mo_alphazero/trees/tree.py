from __future__ import annotations
import numpy as np

from typing import Optional

from mo_alphazero.trees.node import Node
from mo_alphazero.utils.custom_types import State, Action, Vector, Policy


class Tree:
    """A search tree to be used in AlphaZero."""

    def __init__(
            self,
            root: Node,
            temp: float = 1.0
    ):
        """Initialize a search tree."""
        self.temp = temp
        self.root = root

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

    def advance(self, action: Action, state: State) -> Optional[Node]:
        """Advance the tree by one step."""
        try:
            self.root = self.root.children[action]
            if self.root.node_type == 'chance':
                self.root = self.root.children[np.argmax(state)]
            return self.root
        except KeyError:
            return None

    def compute_policy(self) -> Policy:
        """Compute the policy of the root node."""
        scaled_children_visits = self.root.children_visits ** (1 / self.temp)
        return scaled_children_visits / np.sum(scaled_children_visits)

    def return_results(self) -> tuple[Policy, Vector]:
        """Compute the policy and value of the root node."""
        return self.compute_policy(), self.root.value
