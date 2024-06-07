import numpy as np

from typing import Optional, Any

from mo_alphazero.utils.custom_types import Action, SelectionOutput
from mo_alphazero.trees.tree import Node
from mo_alphazero.agents.agent import Agent


class StochasticAgent(Agent):
    def __init__(
            self,
            **kwargs: Any,
    ):
        super().__init__(**kwargs)

    def _select(self, current_node: Node, root_action: Optional[Action] = None) -> tuple[Node, SelectionOutput]:
        """Perform the selection step of AlphaZero. This uses an action-selection mechanism, usually UCB."""
        should_expand = True
        action = root_action or self._select_action(current_node)
        while 1:
            next_state, reward, terminated, truncated, info = self.mcts_env.step(action)
            if action in current_node.children:
                current_node = current_node.children[action]  # Extract the chance node.
                next_state_action = np.argmax(next_state)
                if next_state_action in current_node.children:
                    current_node = current_node.children[next_state_action]  # Extract the decision node.
                else:
                    break
            else:
                break
            if terminated or truncated:  # Only reached if the node is already expanded and the episode is finished.
                should_expand = False
                break
            action = self._select_action(current_node)

        selection_output = SelectionOutput(
            action=action,
            reward=reward,
            next_state=next_state,
            done=terminated or truncated,
            should_expand=should_expand,
            info=info,
        )
        return current_node, selection_output

    def _expand_decision_node(self, current_node: Node, selection_output: SelectionOutput) -> Node:
        """Expand a decision node by adding a chance node as child and then expanding it."""
        current_node = current_node.expand(  # Create a chance node
            action=selection_output.action,
            reward=np.zeros(self.num_objectives),  # Associate a zero reward with moving to a chance node.
            value=current_node.value,  # Take value of the decision node.
            children_prior_logits=np.zeros(self.num_states),  # This should never be used.
            valid_actions=np.ones(self.num_states, dtype=bool),  # Assume we can go to every next state.
            node_type='chance'
        )
        return self._expand_chance_node(current_node, selection_output)  # Expand the chance node too.

    def _expand_chance_node(self, current_node: Node, selection_output: SelectionOutput) -> Node:
        """Expand a chance node by adding a decision node as child."""
        selection_output.action = np.argmax(selection_output.next_state)  # The action is the next state in this case.
        return super()._expand(current_node, selection_output)

    def _expand(self, current_node: Node, selection_output: SelectionOutput) -> Node:
        """Perform the expansion step of AlphaZero."""
        if current_node.node_type == 'decision':  # If this is a decision node, the action was not yet take.
            return self._expand_decision_node(current_node, selection_output)
        else:  # If this is a chance node, the action was already taken but the transition was not seen before.
            return self._expand_chance_node(current_node, selection_output)
