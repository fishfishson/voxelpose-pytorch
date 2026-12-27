"""Per-channel affine transforms for fixed inference weights."""

import torch
from torch import nn


class ChannelAffine(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels), requires_grad=False)
        self.bias = nn.Parameter(torch.zeros(channels), requires_grad=False)

    def forward(self, x):
        if x.ndim == 4:
            # A zero center and unit variance give a fused channel-wise affine
            # transform on channels-last images.
            return torch.nn.functional.batch_norm(
                x,
                torch.zeros_like(self.weight),
                torch.ones_like(self.weight),
                self.weight,
                self.bias,
                eps=0.0,
            )
        shape = (1, -1) + (1,) * (x.ndim - 2)
        return torch.addcmul(self.bias.view(shape), x, self.weight.view(shape))
