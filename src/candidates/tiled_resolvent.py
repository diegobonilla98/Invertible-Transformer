import math
from functools import lru_cache

import torch
from torch import nn


@lru_cache(maxsize=256)
def tile_schedule(length, radix, device):
    stride = 1
    schedules = []
    while stride < length:
        width = min(radix, (length + stride - 1) // stride)
        starts = torch.arange(0, length, stride * radix, device=device)
        offsets = torch.arange(stride, device=device)
        first = (starts[:, None] + offsets).flatten()
        first = first[first < length]
        indices = first[:, None] + stride * torch.arange(width, device=device)
        valid = indices < length
        indices = indices.clamp_max(length - 1)
        sorted_tiles = torch.where(valid, indices, length).flatten().argsort()[:length]
        schedules.append((indices, valid, sorted_tiles))
        stride *= radix
    return schedules


class TileResolvent(nn.Module):
    def __init__(self, address_width, value_width, heads=3, radix=4, static=False):
        super().__init__()
        if min(address_width, value_width, heads) < 1 or radix < 2:
            raise ValueError("Widths and head count must be positive, and radix must be at least two.")
        self.heads = heads
        self.value_width = value_width
        self.radix = radix
        self.static = static
        self.query_key = nn.Linear(address_width + 3, 6 * heads)
        self.direction = nn.Parameter(torch.randn(heads, value_width) / math.sqrt(value_width))
        self.strength = nn.Parameter(torch.full((heads,), 0.1))
        self.base = nn.Parameter(torch.zeros(value_width))

    def plans(self, address, factorize=True):
        length = address.size(1)
        phase = 2 * math.pi * torch.arange(length, device=address.device, dtype=address.dtype) / length
        position = torch.stack((phase.sin(), phase.cos(), (2 * phase).cos()), -1)
        position = position.expand(address.size(0), -1, -1)
        context = torch.zeros_like(address) if self.static else address
        q, k = self.query_key(torch.cat((context, position), -1)).reshape(*context.shape[:2], 2, self.heads, 3).unbind(2)
        directions = self.direction / (0.25 + self.direction.square().sum(-1, keepdim=True)).sqrt()
        strengths = 1.6 * self.strength.sigmoid()
        plans = []
        for indices, valid, restore in tile_schedule(length, self.radix, address.device):
            query, key = q[:, indices].transpose(2, 3), k[:, indices].transpose(2, 3)
            scores = 3 * query.tanh() @ key.tanh().mT
            weights = scores.masked_fill(~valid[None, :, None, None], -torch.inf).softmax(-1)
            uniform = valid.to(address.dtype) / valid.sum(-1, keepdim=True)
            weights = weights - uniform[None, :, None, None, :]
            weights = weights * valid[None, :, None, :, None]
            basis = torch.einsum("bghij,hv,h->bghijv", weights, directions, strengths)
            basis = basis.flatten(-2).flatten(-3, -2) / math.sqrt(self.heads)
            factor = None
            if factorize:
                interior = basis @ basis.mT
                eye = torch.eye(interior.size(-1), device=address.device, dtype=address.dtype)
                factor = torch.linalg.cholesky(eye + interior)
            plans.append((indices, valid, restore, basis, factor))
        return plans

    def apply_plan(self, value, plan, inverse):
        indices, _, restore, basis, factor = plan
        tiled = value[:, indices].flatten(-2).unsqueeze(-1)
        projected = basis @ tiled
        if inverse:
            output = tiled + basis.mT @ projected
        else:
            output = tiled - basis.mT @ torch.cholesky_solve(projected, factor)
        return output.reshape(value.size(0), -1, value.size(-1))[:, restore]

    def forward(self, address, value, inverse=False):
        plans = self.plans(address)
        diagonal = 0.7 * self.base.tanh()
        scale = (-diagonal if inverse else diagonal).exp()
        value = value * scale
        for plan in plans:
            value = self.apply_plan(value, plan, inverse)
        for plan in reversed(plans):
            value = self.apply_plan(value, plan, inverse)
        value = value * scale
        total = 2 * address.size(1) * diagonal.sum() + value.new_zeros(value.size(0))
        for _, _, _, _, factor in plans:
            total = total - 4 * factor.diagonal(dim1=-2, dim2=-1).log().sum((1, 2))
        return value, -total if inverse else total
