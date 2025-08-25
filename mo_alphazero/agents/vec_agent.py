import torch
import numpy as np

from typing import Any, Optional
from torch.utils.data import Dataset

from mo_alphazero.utils.custom_types import Vector, Policy, VecTrainResults, Episode
from mo_alphazero.agents.scalar_agent import ScalarAgent
from mo_alphazero.trees.vec_node import VecNode


class VecAgent(ScalarAgent):
    """A multi-objective AlphaZero agent that uses an extended network and predicts expected vectors."""

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)

    def scalar_values(self, values: torch.Tensor) -> torch.Tensor:
        return self.u_func(values)

    def train(self, model_checkpoint: int = 0, dataset: Optional[Dataset] = None) -> list[VecTrainResults]:
        """Train the model from a dataset of MCTS trajectories."""
        scalar_train_results = super().train(model_checkpoint=model_checkpoint, dataset=dataset)
        vec_train_results = []
        for res in scalar_train_results:
            v0_np = np.array(res.v0)
            vec_result = VecTrainResults(u0=self.u_func(v0_np), **res.__dict__)
            vec_train_results.append(vec_result)
        return vec_train_results

    def _raw_utilities(self, x: np.ndarray, normalise: bool = False) -> np.ndarray:
        """Compute the raw utilities."""
        return self.u_func(x, normalise=normalise)

    def _terminal_node_value(self, total_return: Vector) -> Vector:
        """Compute the value of a terminal node."""
        return total_return

    def add_to_buffer(self, episode: Episode, total_return: Vector):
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
