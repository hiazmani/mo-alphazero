import os
import uuid
import torch
import numpy as np

from torch.utils.data import TensorDataset, ConcatDataset
from mo_alphazero.custom_types import Sample, Episode


class ReplayBuffer:
    """Generic replay buffer."""

    def __init__(
            self,
            num_objectives: int = 2,
            gamma: float = 1.0,
            keep_iters: int = 1,
            real_frac: float = 0.5,  # The fraction of observed value vs. mcts value to use for training.
            real_frac_decay: float = 1.0,  # The decay factor for the real fraction.
            buffer_dir: str = 'replay_buffers'
    ):
        """Initialize the replay buffer."""
        self.num_objectives = num_objectives
        self.gamma = gamma
        self.keep_iters = keep_iters
        self.real_frac = real_frac
        self.real_frac_decay = real_frac_decay
        self.buffer_dir = buffer_dir

        self.buffer = []

    def add(self, episode: Episode):
        """Add a completed trajectory to the buffer with its total reward."""
        total_reward = np.zeros(self.num_objectives)
        for transition in reversed(episode):
            total_reward = transition.reward + self.gamma * total_reward
            value = self.real_frac * total_reward + (1 - self.real_frac) * transition.value
            sample = Sample(
                state=transition.state,
                accrued_reward=transition.accrued_reward,
                value=value,
                policy=transition.policy
            )
            self.buffer.append(sample)
        self.real_frac *= self.real_frac_decay

    def to_tensor_dataset(self) -> TensorDataset:
        """Create a dataset from the replay buffer."""
        states = []
        accrued_rewards = []
        policies = []
        values = []

        for sample in self.buffer:
            states.append(sample.state)
            accrued_rewards.append(sample.accrued_reward)
            policies.append(sample.policy)
            values.append(sample.value)

        states = torch.tensor(np.array(states), dtype=torch.float32)
        accrued_rewards = torch.tensor(np.array(accrued_rewards), dtype=torch.float32)
        policies = torch.tensor(np.array(policies), dtype=torch.float32)
        values = torch.tensor(np.array(values), dtype=torch.float32)
        dataset = TensorDataset(states, accrued_rewards, policies, values)
        return dataset

    def save_to_tensor_dataset(self, curr_model_chkpt: int):
        """Save the replay buffer as a dataset of tensors."""
        tensor_dataset = self.to_tensor_dataset()
        filename = f'{self.buffer_dir}/{uuid.uuid4()}_{curr_model_chkpt}.pt'
        torch.save(tensor_dataset, filename)

    def load_tensor_dataset(self, curr_model_chkpt: int) -> ConcatDataset:
        """Load the replay buffer as a dataset of tensors."""
        buffer_files = [f_name for f_name in os.listdir(self.buffer_dir) if f_name.endswith('.pt')]
        keep_buffer_files = []
        for f_name in buffer_files:
            if int(f_name.split('_')[-1].split('.')[0]) > curr_model_chkpt - self.keep_iters:
                keep_buffer_files.append(f_name)
            else:
                os.remove(os.path.join(self.buffer_dir, f_name))
        buffers = [torch.load(os.path.join(self.buffer_dir, f_name)) for f_name in keep_buffer_files]
        return ConcatDataset(buffers)

    def clear(self):
        """Clear the buffer."""
        self.buffer = []
        self.partial_traj = []

    def __len__(self) -> int:
        """Get the size of the buffer."""
        return len(self.buffer)

    def __repr__(self) -> str:
        """Get the string representation of the buffer."""
        return f'ReplayBuffer: {len(self)} total samples - {len(self.buffer)} in buffer'
