import numpy as np

from mo_alphazero.custom_types import Transition, Sample
from collections import deque


class ReplayBuffer:
    """Generic replay buffer."""

    def __init__(self,
                 num_objectives: int = 2,
                 gamma: float = 1.0,
                 keep_iters: int = 1,
                 real_frac: float = 0.5,  # The fraction of observed value vs. mcts value to use for training.
                 real_frac_decay: float = 1.0  # The decay factor for the real fraction.
                 ):
        """Initialize the replay buffer."""
        self.num_objectives = num_objectives
        self.gamma = gamma
        self.keep_iters = keep_iters
        self.real_frac = real_frac
        self.real_frac_decay = real_frac_decay

        self.dataset = deque(maxlen=keep_iters)  # A dataset of recently filled buffers.
        self.buffer = []
        self.partial_traj = []

    def add(self, transition: Transition):
        """Add a new transition to the buffer."""
        self.partial_traj.append(transition)

        if transition.terminated or transition.truncated:
            self._add_partial_to_buffer()

    def _add_partial_to_buffer(self):
        """Add a completed trajectory to the buffer with its total reward."""
        total_reward = np.zeros(self.num_objectives)
        for transition in reversed(self.partial_traj):
            total_reward = transition.reward + self.gamma * total_reward
            value = self.real_frac * total_reward + (1 - self.real_frac) * transition.mcts_value
            self.buffer.append(Sample(state=transition.state, value=value, policy=transition.policy))
        self.partial_traj = []
        self.real_frac *= self.real_frac_decay

    def init_new_buffer(self):
        """Initialise a new buffer by adding the previous one to the dataset and initialising an empty buffer."""
        self.dataset.append(self.buffer)
        self.buffer = []

    def flat_dataset(self) -> np.ndarray:
        """Get the dataset as a flat numpy array."""
        return np.concatenate(self.dataset, axis=0)

    def __len__(self) -> int:
        """Get the size of the buffer."""
        return sum(len(buffer) for buffer in self.dataset) + len(self.buffer)

    def __repr__(self) -> str:
        """Get the string representation of the buffer."""
        return f'ReplayBuffer: {len(self)} total samples - {len(self.buffer)} in buffer'
