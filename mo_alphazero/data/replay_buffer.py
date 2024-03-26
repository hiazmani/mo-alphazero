import os
import uuid
import torch
import shutil
import numpy as np

from torch.utils.data import TensorDataset, ConcatDataset
from mo_alphazero.utils.custom_types import Sample, Episode


class ReplayBuffer:
    """Generic replay buffer."""

    def __init__(
            self,
            exp_id: str,
            num_objectives: int = 2,
            gamma: float = 1.0,
            keep_iters: int = 1,
            real_frac: float = 0.5,  # The fraction of observed value vs. mcts value to use for training.
            real_frac_decay: float = 1.0,  # The decay factor for the real fraction.
            buffer_dir: str = 'replay_buffers'
    ):
        """Initialize the replay buffer."""
        self.exp_id = exp_id
        self.num_objectives = num_objectives
        self.gamma = gamma
        self.keep_iters = keep_iters
        self.real_frac = real_frac
        self.real_frac_decay = real_frac_decay
        self.buffer_dir = os.path.join(buffer_dir, exp_id)

        self.buffer = []

    def add(self, episode: Episode):
        """Add a completed trajectory to the buffer with its total reward."""
        total_return = np.zeros(self.num_objectives)
        for transition in reversed(episode):
            total_return = transition.reward + self.gamma * total_return
            value = self.real_frac * total_return + (1 - self.real_frac) * transition.value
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

    def save_to_tensor_dataset(self, model_chkpt: int):
        """Save the replay buffer as a dataset of tensors."""
        tensor_dataset = self.to_tensor_dataset()
        chkpt_dir = os.path.join(self.buffer_dir, str(model_chkpt))
        os.makedirs(chkpt_dir, exist_ok=True)
        file_p = os.path.join(chkpt_dir, f"{uuid.uuid4()}.pt")
        torch.save(tensor_dataset, file_p)

    def load_tensor_dataset(self, last_chkpt: int, remove_old: bool = True) -> ConcatDataset:
        """Load the replay buffer as a dataset of tensors."""
        if remove_old:
            dir_op = lambda d: shutil.rmtree(d)  # Necessary to remove non-empty folders.
        else:
            dir_op = lambda d: None

        included_dirs = []
        for d in os.listdir(self.buffer_dir):
            d_path = os.path.join(self.buffer_dir, d)
            if os.path.isdir(d_path) and int(d) >= last_chkpt - self.keep_iters:
                included_dirs.append(d_path)
            else:
                dir_op(d_path)

        buffer_files = [os.path.join(d, f) for d in included_dirs for f in os.listdir(d) if f.endswith('.pt')]
        buffers = [torch.load(f) for f in buffer_files]
        return ConcatDataset(buffers)

    def get_num_chunks(self, chkpt: int) -> int:
        """Get the chunks for a checkpoint."""
        chkpt_dir = os.path.join(self.buffer_dir, str(chkpt))
        if not os.path.exists(chkpt_dir):
            return 0
        return len([f for f in os.listdir(chkpt_dir) if f.endswith('.pt')])

    def clear(self):
        """Clear the buffer."""
        self.buffer = []

    def __len__(self) -> int:
        """Get the size of the buffer."""
        return len(self.buffer)

    def __repr__(self) -> str:
        """Get the string representation of the buffer."""
        return f'ReplayBuffer: {len(self)} total samples - {len(self.buffer)} in buffer'
