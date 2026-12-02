import math

import torch
from torch import nn
from torch.nn import functional as functional


class AttentionCoupling(nn.Module):
    def __init__(self, features, width, heads=2, positional=False):
        super().__init__()
        self.split = features // 2
        self.heads = heads
        self.positional = positional
        self.project = nn.Linear(self.split + (4 if positional else 0), 3 * width)
        self.output = nn.Linear(width + self.split, 2 * (features - self.split))
        nn.init.normal_(self.output.weight, std=0.035)
        nn.init.zeros_(self.output.bias)

    def _transform(self, x, direction):
        fixed, active = x[..., :self.split], x[..., self.split:]
        context = fixed
        if self.positional:
            grid = (torch.arange(x.shape[-2], device=x.device, dtype=x.dtype) + 0.5) * (2 * math.pi / x.shape[-2])
            position = torch.stack((grid.sin(), grid.cos(), (2 * grid).sin(), (2 * grid).cos()), dim=-1)
            position = position.expand(*fixed.shape[:-1], 4)
            context = torch.cat((fixed, position), dim=-1)
        keys = self.project(context).reshape(*fixed.shape[:-1], 3, self.heads, -1)
        query, key, value = keys.unbind(dim=-3)
        messages = functional.scaled_dot_product_attention(
            query.transpose(-2, -3), key.transpose(-2, -3), value.transpose(-2, -3)
        )
        messages = messages.transpose(-2, -3).reshape(*fixed.shape[:-1], -1)
        shift, scale = self.output(torch.cat((fixed, functional.silu(messages)), dim=-1)).chunk(2, dim=-1)
        scale = 0.75 * torch.tanh(scale)
        if direction == 1:
            result = active * torch.exp(scale) + shift
        else:
            result = (active - shift) * torch.exp(-scale)
        return torch.cat((fixed, result), dim=-1), direction * scale.sum(dim=(-2, -1))

    def forward(self, x):
        return self._transform(x, 1)

    def inverse(self, y):
        return self._transform(y, -1)


class IdentityMixer(nn.Module):
    def forward(self, x):
        return x, x.new_zeros(x.shape[:-2])

    def inverse(self, y):
        return self.forward(y)
