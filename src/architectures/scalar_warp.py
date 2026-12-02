import math

import torch
from torch import nn


def rational_warp(x, a, direction):
    if direction == 1:
        u = x.square()
        fraction = 1 - (1 + u).reciprocal()
        y = x * torch.sqrt(1 + (a - 1) * fraction)
    else:
        v = x.square()
        limited = v.clamp_max(1)
        bias = 1 - limited
        small = 2 / (torch.sqrt(bias.square() + 4 * a * limited) + bias)
        reciprocal = v.clamp_min(1).reciprocal()
        bias = reciprocal - 1
        large = (torch.sqrt(bias.square() + 4 * a * reciprocal) - bias) / (2 * a)
        y = x * torch.sqrt(torch.where(v <= 1, small, large))
        u = y.square()
        fraction = 1 - (1 + u).reciprocal()
    jacobian = 0.5 * torch.log1p((a - 1) * fraction)
    jacobian = jacobian + torch.log1p((a - 1) * fraction / (1 + a * u))
    return y, direction * jacobian.sum(dim=(-2, -1))


class SharedScalarWarp(nn.Module):
    def __init__(self, initial_a=1.0, log_bound=0.9):
        super().__init__()
        if not math.isfinite(initial_a) or initial_a <= 0 or not math.isfinite(log_bound) or log_bound <= 0:
            raise ValueError("the initial scale and log bound must be positive finite scalars")
        initial = math.log(initial_a) / log_bound
        if abs(initial) >= 1:
            raise ValueError("the initial scale must lie strictly inside the configured bound")
        self.log_bound = log_bound
        self.shape = nn.Parameter(torch.tensor(math.atanh(initial)))

    def _transform(self, inputs, direction):
        dtype = inputs.dtype
        x = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        a = (self.log_bound * self.shape.to(x).tanh()).exp()
        y, logdet = rational_warp(x, a, direction)
        return y.to(dtype), logdet

    def forward(self, x):
        return self._transform(x, 1)

    def inverse(self, y):
        return self._transform(y, -1)
