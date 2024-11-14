import torch
from typing import Optional
from torch.utils.data import TensorDataset


def setup_dataset(
        vectors: torch.Tensor,
        repeats: torch.Tensor,
        shuffle: bool = True,
        noise_std: Optional[float] = None,
) -> TensorDataset:
    """
    Vectors is a 2D tensor of shape (n, m) where n is the number of different vectors and m is the dimension.
    Repeats is a 1D tensor of shape (n,) where each element is the number of times the corresponding vector should be
    repeated in the dataset.
    """
    returns = torch.cat([v.repeat(r, 1).to(torch.float32) for v, r in zip(vectors, repeats)], dim=0)
    if shuffle:
        returns = returns[torch.randperm(returns.shape[0])]
    if noise_std is not None:
        returns += torch.randn_like(returns) * noise_std
    states = torch.zeros((returns.shape[0], 1), dtype=torch.float32)
    accrued_rewards = torch.zeros_like(returns)
    policies = torch.zeros_like(states)
    dataset = TensorDataset(states, accrued_rewards, policies, returns)
    return dataset


if __name__ == "__main__":
    vec1 = torch.tensor([1, 0])
    vec2 = torch.tensor([0, 1])
    vec3 = torch.tensor([1, -1])
    vec1_repeats = 2
    vec2_repeats = 3
    vec3_repeats = 1
    dataset = setup_dataset(
        vectors=torch.stack([vec1, vec2, vec3]),
        repeats=torch.tensor([vec1_repeats, vec2_repeats, vec3_repeats]),
        shuffle=True,
    )
