import torch
from mo_alphazero.data.replay_buffer import ReplayBuffer
from torch.utils.data import TensorDataset


def create_dataset(rb: ReplayBuffer) -> TensorDataset:
    """Create a dataset from the replay buffer."""
    states = []
    policies = []
    values = []
    for transition in rb.buffer:
        states.append(transition.state)
        policies.append(transition.policy)
        values.append(transition.value)
    states = torch.tensor(states)
    policies = torch.tensor(policies)
    values = torch.tensor(values)
    dataset = TensorDataset(states, policies, values)
    return dataset
