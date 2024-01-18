import numpy as np
from typing import Dict
from mo_alphazero.custom_types import Action, State, TreeNode


class Node:
    """A node in a search tree."""

    def __init__(self,
                 parent_action: Action,
                 state_emb: State,
                 value: np.ndarray,
                 children_prior_logits: np.ndarray,
                 valid_actions: np.ndarray,
                 parent: TreeNode | None,
                 num_objectives: int = 2):
        """Initialize a node."""
        # Set node attributes.
        self.parent_action = parent_action
        self.state_emb = state_emb
        self.value = value
        self.children_prior_logits = np.expand_dims(children_prior_logits, -1)
        self.valid_actions = valid_actions
        self.parent = parent
        self.num_objectives = num_objectives

        # Set node properties.
        self.num_children = len(valid_actions)
        self.children: Dict[Action, TreeNode] = {}
        self.children_visits = np.zeros((self.num_children, 1))
        self.children_rewards = np.zeros((self.num_children, num_objectives))
        self.children_values = np.zeros((self.num_children, num_objectives))

    def __repr__(self):
        node_str = f"Node(parent_action={self.parent_action}, "
        node_str += f"state_emb={self.state_emb}, "
        node_str += f"value={self.value}, "
        node_str += f"children_prior_logits={self.children_prior_logits}, "
        node_str += f"valid_actions={self.valid_actions}, "
        node_str += f"parent={self.parent}, "
        node_str += f"num_objectives={self.num_objectives})"
        return node_str

    def expand(self,
               action: Action,
               next_state_emb: State,
               reward: np.ndarray,
               value: np.ndarray,
               children_prior_logits: np.ndarray,
               valid_actions: np.ndarray):
        """Add a child to the node."""
        self.children[action] = Node(parent_action=action,
                                     state_emb=next_state_emb,
                                     value=value,
                                     children_prior_logits=children_prior_logits,
                                     valid_actions=valid_actions,
                                     parent=self,
                                     num_objectives=self.num_objectives)
        self.children_visits[action] += 1
        self.children_rewards[action] = reward
        return self.children[action]

    def compute_q_values(self, gamma: float):
        """Compute the Q-values of the node."""
        return self.children_rewards + gamma * self.children_values


class Tree:
    """A search tree to be used in AlphaZero.

    A search tree is composed of nodes which are connected by edges that represent "reachability" between states.
    """

    def __init__(self,
                 num_objectives: int,
                 root_state_emb: State,
                 root_value: np.ndarray,
                 root_children_prior_logits: np.ndarray,
                 root_valid_actions: np.ndarray):
        """Initialize a search tree."""
        self.root = Node(parent_action=None,
                         state_emb=root_state_emb,
                         value=root_value,
                         children_prior_logits=root_children_prior_logits,
                         valid_actions=root_valid_actions,
                         parent=None,
                         num_objectives=num_objectives)

    def __repr__(self):
        return f"Tree(depth={self.tree_depth()})"

    def _tree_depth(self, node: TreeNode):
        """Return the depth of the tree by recursively traversing the tree."""
        if len(node.children) == 0:
            return 1
        else:
            return 1 + max(self._tree_depth(child) for child in node.children.values())

    def tree_depth(self):
        """Return the depth of the tree by recursively traversing the tree."""
        return self._tree_depth(self.root)

    def advance(self, action: Action):
        """Advance the tree by one step."""
        self.root = self.root.children[action]

    def compute_policy(self):
        """Compute the policy of the root node."""
        return np.squeeze(self.root.children_visits / np.sum(self.root.children_visits))
