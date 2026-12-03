import math
from functools import lru_cache

import torch
from torch import nn

from src.candidates.stable_slot_transport import hyperbolic_stretch


@lru_cache(maxsize=256)
def butterfly_pairs(length, stride, device):
    indices = torch.arange(length, device=device)
    left = indices[((indices & stride) == 0) & (indices + stride < length)]
    return left, left + stride


class SpectralContext(nn.Module):
    def __init__(self, address_width, value_width, heads=2, static=False):
        super().__init__()
        if address_width < 1 or heads < 1 or value_width % heads:
            raise ValueError("Use a positive address width and equal nonempty head widths.")
        self.heads = heads
        self.value_width = value_width
        self.static = static
        self.project = nn.Linear(address_width + 3, 5 * heads)
        self.gains = nn.Linear(address_width + 3, value_width)
        self.angle = nn.Parameter(torch.linspace(0.45, 0.8, heads))
        nn.init.normal_(self.gains.weight, std=0.07)
        nn.init.zeros_(self.gains.bias)

    def analyze(self, address):
        length = address.size(1)
        step = torch.arange(length, device=address.device)
        phase = 2 * math.pi * step.to(address.dtype) / max(length, 1)
        position = torch.stack((phase.sin(), phase.cos(), 1 - 2 * (step % 2).to(address.dtype)), -1)
        position = position.expand(address.size(0), -1, -1)
        context = torch.zeros_like(address) if self.static else address
        controls = torch.cat((context, position), dim=-1)
        q, k, f, g, bias = self.project(controls).tanh().reshape(*controls.shape[:2], 5, self.heads).unbind(2)
        modes = self.gains(controls)
        levels = (length - 1).bit_length()
        strides = [1 << idx for idx in range(levels)]
        if length & (length - 1):
            strides = strides + strides[-2::-1]
        plans = []
        for stride in strides:
            left, right = butterfly_pairs(length, stride, address.device)
            correlation = q[:, left] * k[:, right] - q[:, right] * k[:, left]
            numerator = f[:, left] + g[:, right] + (bias[:, left] + bias[:, right]) * 0.5
            angle = self.angle + 0.55 * (correlation + numerator).tanh()
            plans.append((left, right, angle.cos().unsqueeze(-1), angle.sin().unsqueeze(-1)))
        return plans, 1.15 * modes.tanh()

    def basis(self, values, plans, transpose=False):
        for left, right, cosine, sine in reversed(plans) if transpose else plans:
            if transpose:
                values = self.channel_mix(values, transpose=True).roll(-1, dims=-1)
            left_values = values[:, left].unflatten(-1, (self.heads, self.value_width // self.heads))
            right_values = values[:, right].unflatten(-1, (self.heads, self.value_width // self.heads))
            sine = -sine if transpose else sine
            new_left = (cosine * left_values + sine * right_values).flatten(-2)
            new_right = (cosine * right_values - sine * left_values).flatten(-2)
            values = values.index_copy(1, left, new_left).index_copy(1, right, new_right)
            if not transpose:
                values = self.channel_mix(values.roll(1, dims=-1))
        return values

    def channel_mix(self, values, transpose=False):
        size = self.value_width - self.value_width % 2
        x, y = values[..., :size].unflatten(-1, (-1, 2)).unbind(-1)
        sign = -1 if transpose else 1
        mixed = (torch.stack((x + sign * y, y - sign * x), -1) * (2**-0.5)).flatten(-2)
        return torch.cat((mixed, values[..., size:]), -1)

    def forward(self, address, values, inverse=False):
        plans, scale = self.analyze(address)
        if inverse:
            scale = -scale
        coordinates = self.basis(values, plans)
        output = self.basis(coordinates * scale.exp(), plans, transpose=True)
        return output, scale.sum((1, 2))


class GramContext(nn.Module):
    def __init__(self, address_width, value_width, rank=8, static=False):
        super().__init__()
        self.static = static
        self.project = nn.Linear(address_width + 3, rank)
        self.gains = nn.Parameter(torch.linspace(-0.2, 0.2, value_width))

    def forward(self, address, values, inverse=False):
        length = address.size(1)
        phase = 2 * math.pi * torch.arange(length, device=values.device, dtype=values.dtype) / length
        position = torch.stack((phase.sin(), phase.cos(), (2 * phase).cos()), -1)
        position = position.expand(address.size(0), -1, -1)
        context = torch.zeros_like(address) if self.static else address
        basis = self.project(torch.cat((context, position), -1)).tanh()
        size = basis.size(-1)
        basis = basis / math.sqrt(length * size)
        gains = 0.9 * self.gains.tanh()
        gram = basis.mT @ basis
        eye = torch.eye(size, device=values.device, dtype=values.dtype)
        update = basis.mT @ values
        matrices = eye + gains[None, :, None, None] * gram[:, None]
        if inverse:
            update = torch.linalg.solve(matrices, update.mT.unsqueeze(-1)).squeeze(-1).mT
        adjustment = (basis @ update) * gains
        logdet = torch.linalg.slogdet(matrices).logabsdet.sum(1)
        if inverse:
            return values - adjustment, -logdet
        return values + adjustment, logdet


class SpectralFlow(nn.Module):
    def __init__(self, width, address_width, heads=2, static=False, identity_chart=False):
        super().__init__()
        payload_width = width - address_width
        self.address_width = address_width
        self.chart = nn.Linear(payload_width, address_width)
        self.motion = nn.Parameter(torch.zeros(address_width))
        self.location = nn.Linear(address_width, payload_width)
        self.attention = SpectralContext(address_width, payload_width, heads, static)
        self.identity_chart = identity_chart

    def forward(self, x, inverse=False, bypass=False):
        raw, value = x.split((self.address_width, x.size(-1) - self.address_width), -1)
        address = raw if self.identity_chart else raw + 0.35 * self.chart(value).tanh()
        motion = 0.35 * self.motion.tanh()
        if inverse:
            source, address_ld = hyperbolic_stretch(address, -motion)
            target = source
        else:
            source = address
            target, address_ld = hyperbolic_stretch(address, motion)
        location = self.location(source)
        if inverse:
            value = value - location
        if bypass:
            value_ld = x.new_zeros(x.size(0))
        else:
            value, value_ld = self.attention(source, value, inverse)
        if not inverse:
            value = value + location
        raw = target if self.identity_chart else target - 0.35 * self.chart(value).tanh()
        return torch.cat((raw, value), -1), value_ld + address_ld.sum((1, 2))
