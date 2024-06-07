import torch.nn as nn


class View(nn.Module):
    """A view layer to reshape the tensor."""

    def __init__(self):
        super(View, self).__init__()

    def forward(self, x):
        if len(x.shape) == 3:  # Not batched: (C, H, W).
            return x.view(-1)
        return x.view(x.shape[0], -1)  # Batched: (B, C, H, W).
