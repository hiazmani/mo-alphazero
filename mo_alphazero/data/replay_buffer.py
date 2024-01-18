import numpy as np

from mo_alphazero.custom_types import Sample


class ReplayBuffer:
    """Generic replay buffer."""

    def __init__(self, num_objectives: int = 2, gamma: float = 1.0):
        """Initialize the replay buffer."""
        self.num_objectives = num_objectives
        self.gamma = gamma
        self.buffer = []
        self.partial = []

    def add(self, sample: Sample, done: bool):
        """Add a new sample to the buffer."""
        self.partial.append(sample)
        if done:
            self._add_partial_to_buffer()

    def _add_partial_to_buffer(self):
        """Add a completed trajectory to the buffer with its total reward."""
        total_reward = np.zeros(self.num_objectives)
        for sample in reversed(self.partial):
            total_reward = sample.value + self.gamma * total_reward
            sample.value = total_reward
        self.buffer.extend(self.partial)
        self.partial = []

    def clear(self):
        """Clear the buffer."""
        self.buffer.clear()

    def __len__(self) -> int:
        """Get the size of the buffer."""
        return self.buffer.__len__()

    def __repr__(self) -> str:
        """Get the string representation of the buffer."""
        return self.buffer.__repr__()
