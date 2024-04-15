import numpy as np

from typing import Any

from mo_alphazero.utils.custom_types import Vector, Policy, VecTrainResults, Episode
from mo_alphazero.agents.scalar_agent import ScalarAgent
from mo_alphazero.trees.vec_node import VecNode


class VecAgent(ScalarAgent):
    """A multi-objective AlphaZero agent that uses an extended network and predicts expected vectors."""

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)

    def train(self) -> list[VecTrainResults]:
        """Train the model from a dataset of MCTS trajectories."""
        scalar_train_results = super().train()
        vec_train_results = []
        for res in scalar_train_results:
            vec_result = VecTrainResults(
                epoch=res.epoch,
                u0=self.u_func(res.u0),
                v0=res.u0,
                loss=res.loss,
                value_loss=res.value_loss,
                policy_loss=res.policy_loss,
                entropy_loss=res.entropy_loss,
                grad_norm=res.grad_norm,
            )
            vec_train_results.append(vec_result)
        return vec_train_results

    def policy_expected_utility(self) -> np.ndarray:
        """Compute the expected utility of the current policy."""
        state, accrued_reward, _ = self._reset_env()
        _, value = self.get_logits_and_value(state, accrued_reward)
        return value

    def _raw_utilities(self, x: np.ndarray, normalise: bool = False) -> np.ndarray:
        """Compute the raw utilities."""
        return self.u_func(x, normalise=normalise)

    def _terminal_node_value(self, total_return: Vector) -> Vector:
        """Compute the value of a terminal node."""
        return total_return

    def _add_to_buffer(self, episode: Episode, total_return: Vector):
        """Add the episode to the replay buffer."""
        self.buffer.add(episode, total_return)

    def _init_root_node(
            self,
            accrued_reward: Vector,
            value: Vector,
            prior_logits: Policy,
            root_valid_actions: np.ndarray,
    ) -> VecNode:
        """Initializes tree state at search root."""
        return VecNode(
            parent_action=-1,
            accrued_reward=accrued_reward,
            value=value,
            children_prior_logits=prior_logits,
            valid_actions=root_valid_actions,
            parent=None,
            num_objectives=self.num_objectives,
            gamma=self.gamma,
        )
