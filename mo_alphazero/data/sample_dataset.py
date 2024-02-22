import torch
import numpy as np
from mo_alphazero.data.replay_buffer import ReplayBuffer
from torch.utils.data import TensorDataset


def create_dataset(rb: ReplayBuffer) -> TensorDataset:
    """Create a dataset from the replay buffer."""
    dataset = rb.flat_dataset()
    states = []
    policies = []
    values = []

    for sample in dataset:
        states.append(sample.state)
        policies.append(sample.policy)
        values.append(sample.value)

    states = torch.tensor(np.array(states), dtype=torch.float32)
    policies = torch.tensor(np.array(policies), dtype=torch.float32)
    values = torch.tensor(np.array(values), dtype=torch.float32)
    dataset = TensorDataset(states, policies, values)
    return dataset
