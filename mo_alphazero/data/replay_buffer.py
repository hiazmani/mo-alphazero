import numpy as np

from mo_alphazero.custom_types import Transition, Sample


class ReplayBuffer:
    """Generic replay buffer."""

    def __init__(self):
        """Initialize the replay buffer."""
        self.buffer = []
        self.partial = []

    def add(self, transition: Transition, policy: np.ndarray):
        """Add a new sample to the buffer."""
        self.partial.append(Sample(transition.state, policy, transition.reward))
        if transition.done:
            self._add_partial_to_buffer()

    def _add_partial_to_buffer(self):
        """Add a completed trajectory to the buffer with its total reward."""
        total_reward = sum(sample.value for sample in self.partial)
        for sample in self.partial:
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
