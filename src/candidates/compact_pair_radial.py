import math

import torch
from torch import nn
from torch.nn.functional import linear

from src.candidates.attention_kernel import bounded_attention, signed_factor_attention, two_harmonics
from src.candidates.grouped_quadratic_fibre import quadratic_spline_displacement


class CompactPairRadialTransport(nn.Module):
    def __init__(self, features, heads=2, width=8, bins=4, inner=(0.25, 3.0), outer=(0.125, 4.0),
                 max_deviation=0.8, positional=False, mean_query=False, shift=0, attention_kind="signed",
                 readout_scale=1.0, spline_builder=quadratic_spline_displacement):
        super().__init__()
        if features < 1 or heads < 1 or width < 1 or bins < 3 or not 0 < max_deviation < 1:
            raise ValueError("positive dimensions, at least three bins and a slope budget in (0, 1) are required")
        if len(inner) != 2 or len(outer) != 2 or not 0 < outer[0] < inner[0] < inner[1] < outer[1] < math.inf:
            raise ValueError("expected 0 < outer lower < inner lower < inner upper < outer upper")
        if not isinstance(shift, int) or attention_kind not in ("positive", "signed"):
            raise ValueError("shift must be an integer and attention_kind must be positive or signed")
        if not 0 <= readout_scale < math.inf:
            raise ValueError("readout scale must be finite and nonnegative")
        self.features, self.heads, self.width, self.bins = features, heads, width, bins
        self.inner, self.outer = tuple(inner), tuple(outer)
        self.half_span = 0.5 * (self.inner[1] - self.inner[0])
        self.max_deviation = max_deviation
        self.positional, self.mean_query, self.shift = positional, mean_query, shift
        self.attention_kind, self.readout_scale = attention_kind, readout_scale
        self.spline_builder = spline_builder
        self.project = nn.Linear(2 * features + (4 if positional else 0), 3 * heads * width)
        self.readout = nn.Linear(heads * width, features * (bins - 1), bias=False)
        self.base_table = nn.Parameter(torch.zeros(features, bins - 1))
        nn.init.zeros_(self.readout.weight)

    def _layout(self, x):
        if x.ndim < 2 or x.shape[-2] < 1 or x.shape[-1] != self.features:
            raise ValueError("expected a nonempty token axis and the configured number of features")
        shifted = x.roll(-self.shift, dims=-2) if self.shift and x.shape[-2] > 1 else x
        paired = shifted.shape[-2] - shifted.shape[-2] % 2
        return shifted, shifted[..., :paired, :].unflatten(-2, (paired // 2, 2))

    @staticmethod
    def _step(x):
        x = x.clamp(0, 1)
        return x.square() * (3 - 2 * x)

    def _polar(self, pairs):
        left, right = pairs.unbind(-2)
        peak = torch.maximum(left.detach().abs(), right.detach().abs())
        eligible = (peak > self.outer[0] / math.sqrt(2)) & (peak < self.outer[1])
        safe_left = torch.where(eligible, left, 1)
        safe_right = torch.where(eligible, right, 0)
        radius = torch.hypot(safe_left, safe_right)
        low = self._step((radius - self.outer[0]) / (self.inner[0] - self.outer[0]))
        high = self._step((self.outer[1] - radius) / (self.outer[1] - self.inner[1]))
        guard = torch.where(eligible, low * high, 0)
        active = eligible & (radius > self.inner[0]) & (radius < self.inner[1])
        ratio = guard / radius
        signature = torch.cat((safe_left * ratio, safe_right * ratio), dim=-1)
        return radius, guard, active, signature

    def _tables(self, signature):
        if self.positional:
            signature = torch.cat((signature, two_harmonics(signature)), dim=-1)
        weight = self.project.weight.to(signature).tanh() / math.sqrt(self.project.in_features)
        bias = self.project.bias.to(signature).tanh()
        projected = linear(signature, weight, bias).tanh().unflatten(-1, (3, self.heads, self.width))
        query, key, value = (part.transpose(-3, -2) for part in projected.unbind(-3))
        if self.mean_query:
            query = query.mean(dim=-2, keepdim=True).expand_as(query)
        if self.attention_kind == "signed":
            context = signed_factor_attention(query, key, value)
        else:
            context = bounded_attention(query, key, value, "linear")
        context = context.transpose(-3, -2).flatten(-2)
        scale = self.readout_scale / math.sqrt(self.features * self.readout.in_features)
        offsets = linear(context, self.readout.weight.to(context).tanh() * scale)
        return offsets.unflatten(-1, (self.features, self.bins - 1)) + self.base_table.to(offsets)

    def pair_guards(self, x):
        state = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        _, pairs = self._layout(state)
        _, guard, active, _ = self._polar(pairs)
        return guard, active

    def _transform(self, inputs, direction):
        dtype = inputs.dtype
        x = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        shifted, pairs = self._layout(x)
        if pairs.shape[-3] == 0:
            return inputs, x.new_zeros(x.shape[:-2])
        radius, _, active, signature = self._polar(pairs)
        coordinate = torch.where(active, (radius - self.inner[0]) / self.half_span - 1, 1)
        tables = self._tables(signature)
        delta, logdet = self.spline_builder(coordinate, tables, coordinate.new_ones((1,)), 1.0,
                                             self.max_deviation, direction)
        radial_change = self.half_span * delta[..., 0] / radius
        mapped = (pairs + radial_change[..., None, :] * pairs).flatten(-3, -2)
        if mapped.shape[-2] != shifted.shape[-2]:
            mapped = torch.cat((mapped, shifted[..., -1:, :]), dim=-2)
        if self.shift:
            mapped = mapped.roll(self.shift, dims=-2)
        full_logdet = (logdet[..., 0] + radial_change.log1p()).sum(dim=(-2, -1))
        return mapped.to(dtype), full_logdet

    def forward(self, x):
        return self._transform(x, 1)

    def inverse(self, y):
        return self._transform(y, -1)
