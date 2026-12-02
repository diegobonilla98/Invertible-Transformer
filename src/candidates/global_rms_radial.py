import math

import torch
from torch import nn
from torch.nn.functional import linear

from src.candidates.attention_kernel import signed_factor_attention, two_harmonics
from src.candidates.grouped_quadratic_fibre import quadratic_spline_displacement


class GlobalRMSRadialTransport(nn.Module):
    def __init__(self, features, heads=2, width=8, bins=8, inner=(0.125, 4.0), max_deviation=0.8,
                 positional=False, readout_scale=1.0, scope="sample", guard_lower=None):
        super().__init__()
        if min(features, heads, width) < 1 or bins < 3 or not 0 < max_deviation < 1:
            raise ValueError("positive dimensions, at least three bins and a slope budget in (0, 1) are required")
        if len(inner) != 2 or not 0 < inner[0] < inner[1] < math.inf:
            raise ValueError("the inner annulus must have two finite positive ordered radii")
        guard_lower = 0.5 * inner[0] if guard_lower is None else guard_lower
        if not 0 < guard_lower < inner[0] or not 0 <= readout_scale < math.inf:
            raise ValueError("the guard must start below the inner annulus and readout scale must be finite and nonnegative")
        if scope not in ("sample", "token"):
            raise ValueError("scope must be sample or token")
        self.features, self.heads, self.width, self.bins = features, heads, width, bins
        self.lower, self.upper = inner
        self.half_span = 0.5 * (self.upper - self.lower)
        self.max_deviation, self.guard_lower = max_deviation, guard_lower
        self.positional, self.readout_scale, self.scope = positional, readout_scale, scope
        self.base_table = nn.Parameter(torch.zeros(bins - 1))
        if readout_scale > 0:
            self.project = nn.Linear(features + (4 if positional else 0), 3 * heads * width)
            self.readout = nn.Linear(heads * width, bins - 1, bias=False)
            nn.init.zeros_(self.readout.weight)

    def _scaled_rms(self, x, reduce_dims):
        peak = x.detach().abs().amax(dim=reduce_dims, keepdim=True).clamp_min(self.guard_lower)
        scaled = x / peak
        mean_squared = scaled.square().mean(dim=reduce_dims, keepdim=True)
        positive = mean_squared > 0
        norm = torch.where(positive, mean_squared, 1).sqrt()
        radius = torch.where(positive, peak * norm, 0)
        return scaled, norm, radius

    def _table(self, descriptor):
        if self.positional:
            descriptor = torch.cat((descriptor, two_harmonics(descriptor)), dim=-1)
        weight = self.project.weight.to(descriptor).tanh() / math.sqrt(self.project.in_features)
        projected = linear(descriptor, weight, self.project.bias.to(descriptor).tanh()).tanh()
        projected = projected.unflatten(-1, (3, self.heads, self.width))
        query, key, value = (part.transpose(-3, -2) for part in projected.unbind(-3))
        contextual = query + signed_factor_attention(query, key, value)
        contextual = contextual.transpose(-3, -2).flatten(-2)
        if self.scope == "sample":
            contextual = contextual.mean(dim=-2)
        gain = self.readout_scale / math.sqrt(self.readout.in_features)
        return self.base_table.to(descriptor) + linear(contextual, self.readout.weight.to(descriptor).tanh() * gain)

    def _transform(self, inputs, direction):
        if inputs.ndim < 2 or inputs.shape[-2] < 1 or inputs.shape[-1] != self.features or not inputs.is_floating_point():
            raise ValueError("expected a floating tensor with a nonempty token axis and the configured number of features")
        x = inputs.float() if inputs.dtype in (torch.float16, torch.bfloat16) else inputs
        per_sample = self.scope == "sample"
        scaled, norm, radius = self._scaled_rms(x, (-2, -1) if per_sample else (-1,))
        active = (radius > self.lower) & (radius < self.upper)
        radial = radius[..., 0, 0] if per_sample else radius[..., 0]
        radial_active = active[..., 0, 0] if per_sample else active[..., 0]
        if self.readout_scale > 0:
            if per_sample:
                gate = active.to(x.dtype)
            else:
                fraction = ((radius - self.guard_lower) / (self.lower - self.guard_lower)).clamp(0, 1)
                gate = fraction.square() * (3 - 2 * fraction)
            table = self._table((scaled * (gate / norm)).tanh())
        else:
            table = self.base_table.to(x).expand(*radial.shape, -1)
        safe_radius = torch.where(radial_active, radial, self.lower)
        coordinate = torch.where(radial_active, (safe_radius - self.lower) / self.half_span - 1, 1)
        delta, log_slope = quadratic_spline_displacement(coordinate, table, x.new_ones((1,)), 1.0,
                                                        self.max_deviation, direction)
        radial_change = (self.half_span * delta[..., 0]) / safe_radius
        log_scale = radial_change.log1p()
        if per_sample:
            mapped = x + radial_change[..., None, None] * x
            logdet = log_slope[..., 0] + (x.shape[-2] * self.features - 1) * log_scale
        else:
            mapped = x + radial_change[..., None] * x
            logdet = (log_slope[..., 0] + (self.features - 1) * log_scale).sum(dim=-1)
        return mapped.to(inputs.dtype), logdet

    def forward(self, state):
        return self._transform(state, 1)

    def inverse(self, state):
        return self._transform(state, -1)
