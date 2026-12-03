import math

import torch
from torch import nn


class TemporalSummaryAffine(nn.Module):
    def __init__(self, readout, harmonics=2, angle_limit=0.25, log_scale_limit=0.75):
        super().__init__()
        if harmonics < 0:
            raise ValueError("harmonics must be nonnegative")
        if not math.isfinite(angle_limit) or angle_limit < 0:
            raise ValueError("angle limit must be finite and nonnegative")
        if not math.isfinite(log_scale_limit) or log_scale_limit < 0:
            raise ValueError("log-scale limit must be finite and nonnegative")
        self.readout = readout
        self.harmonics = harmonics
        self.angle_limit = angle_limit
        self.log_scale_limit = log_scale_limit

    def _project(self, first):
        tokens = first.shape[-1]
        available = (tokens - 1) // 2
        modes = min(self.harmonics, available)
        position = (2 * math.pi / tokens) * (torch.arange(tokens, device=first.device, dtype=first.dtype) + 0.5)
        orders = torch.arange(1, modes + 1, device=first.device, dtype=first.dtype)
        arguments = position[:, None] * orders[None, :]
        basis = torch.stack((arguments.sin(), arguments.cos()), dim=-1).flatten(-2)
        harmonic = (first / tokens) @ basis
        mean = (first / tokens).sum(dim=-1, keepdim=True)
        low = mean + (2 * harmonic) @ basis.mT
        missing = 2 * (self.harmonics - modes)
        padding = first.new_zeros((*first.shape[:-1], missing))
        moments = torch.cat((mean, harmonic, padding), dim=-1)
        scale = first.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1)
        scaled_energy = (first / scale).square().mean(dim=-1, keepdim=True)
        bounded_energy = scaled_energy / (scale.reciprocal().square() + scaled_energy)
        return low[..., None], moments, bounded_energy, position, available

    def _rotate(self, first, moments, bounded_energy, position, available, direction):
        order = self.harmonics + 1
        if not self.angle_limit or order > available:
            return first
        tokens = first.shape[-1]
        argument = order * position
        frame = math.sqrt(2 / tokens) * torch.stack((argument.sin(), argument.cos()), dim=-1)
        c0, c1 = (first @ frame).unbind(dim=-1)
        theta = direction * self.angle_limit * (0.5 + moments[..., 0] + 0.5 * bounded_energy[..., 0]).tanh()
        sin_theta = theta.sin()
        cos_delta = -2 * (0.5 * theta).sin().square()
        change = torch.stack((cos_delta * c0 - sin_theta * c1, sin_theta * c0 + cos_delta * c1), dim=-1)
        return first + change @ frame.mT

    def _map(self, x, direction):
        if x.ndim < 2 or not x.shape[-2] or x.shape[-1] != 2:
            raise ValueError("expected a nonempty sequence with two real channels")
        original_dtype = x.dtype
        state = x.float() if original_dtype in (torch.float16, torch.bfloat16) else x
        first = state[..., 0]
        active = state[..., 1:]
        low, moments, energy, position, available = self._project(first)
        offset, raw = self.readout(low, moments, energy)
        log_scale = self.log_scale_limit * raw.tanh()
        affine = active * log_scale.exp() + offset if direction == 1 else (active - offset) * (-log_scale).exp()
        rotated = self._rotate(first, moments, energy, position, available, direction)
        output = torch.cat((rotated[..., None], affine), dim=-1).to(original_dtype)
        return output, direction * log_scale.sum(dim=(-2, -1))

    def forward(self, x):
        return self._map(x, 1)

    def inverse(self, y):
        return self._map(y, -1)
