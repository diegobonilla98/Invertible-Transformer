import math

import torch
from torch import nn
from torch.nn.functional import linear

from src.candidates.attention_kernel import signed_factor_attention, two_harmonics
from src.candidates.harmonic_phase_edges import harmonic_edge, matching_order
from src.candidates.periodic_mobius import radius_statistics


class HarmonicFeatureEdges(nn.Module):
    def __init__(self, features, *, level=0, topology="butterfly", order=1, heads=2, width=5, limit=0.82,
                 positional=True, readout_scale=3.0):
        super().__init__()
        if features < 2 or features % 2 or heads < 1 or width < 1:
            raise ValueError("use an even feature size and positive head widths")
        if not isinstance(level, int) or level < 0 or topology not in ("adjacent", "butterfly"):
            raise ValueError("use a nonnegative layer index and a supported matching")
        if order not in (1, 2) or not 0 < limit < 1 or not 0 <= readout_scale < math.inf:
            raise ValueError("invalid phase order, amplitude limit or readout scale")
        self.features, self.planes = features, features // 2
        self.level, self.topology, self.order = level, topology, order
        self.heads, self.width, self.limit = heads, width, limit
        self.positional, self.readout_scale = positional, readout_scale
        descriptor = features + (4 if positional else 0)
        self.project = nn.Linear(descriptor, 3 * heads * width)
        self.readout = nn.Linear(descriptor + heads * width, features, bias=False)
        self.base = nn.Parameter(torch.zeros(self.planes, 2))
        nn.init.zeros_(self.readout.weight)

    def _amplitudes(self, left, right):
        e_left, g_left = radius_statistics(*left.unbind(-1))
        e_right, g_right = radius_statistics(*right.unbind(-1))
        descriptor = torch.cat((e_left, e_right), dim=-1)
        if self.positional:
            descriptor = torch.cat((descriptor, two_harmonics(descriptor)), dim=-1)
        weights = self.project.weight.to(descriptor).tanh() / math.sqrt(self.project.in_features)
        fields = linear(descriptor, weights, self.project.bias.to(descriptor).tanh()).tanh()
        parts = fields.unflatten(-1, (3, self.heads, self.width)).unbind(-3)
        query, key, value = (part.transpose(-3, -2) for part in parts)
        context = signed_factor_attention(query, key, value).transpose(-3, -2).flatten(-2)
        signal = torch.cat((descriptor, context), dim=-1)
        gain = self.readout_scale / math.sqrt(self.readout.in_features * self.planes)
        bounded_weight = self.readout.weight.to(signal).tanh() * gain
        raw = linear(signal, bounded_weight).unflatten(-1, (self.planes, 2)) + self.base.to(signal).tanh()
        normalized = raw / (1 + raw.square().sum(dim=-1, keepdim=True)).sqrt()
        return (self.limit * g_left * g_right)[..., None] * normalized

    def _transform(self, inputs, direction):
        if inputs.ndim < 2 or inputs.shape[-1] != self.features or inputs.shape[-2] < 1:
            raise ValueError("expected nonempty tokens and configured feature dimension")
        dtype = inputs.dtype
        x = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        positions = torch.arange(x.shape[-2], device=x.device)
        order, count = matching_order(positions, self.topology, self.level)
        if count == 0:
            return inputs, x.new_zeros(x.shape[:-2])
        selected = x.index_select(-2, order)
        paired = selected[..., :2 * count, :].unflatten(-2, (count, 2))
        left, right = (part.unflatten(-1, (self.planes, 2)) for part in paired.unbind(-2))
        amplitude = self._amplitudes(left, right)
        left, right, logdet = harmonic_edge(left, right, direction * amplitude, self.order)
        updated = torch.stack((left.flatten(-2), right.flatten(-2)), dim=-2).flatten(-3, -2)
        if 2 * count != x.shape[-2]:
            updated = torch.cat((updated, selected[..., 2 * count:, :]), dim=-2)
        undo = torch.empty_like(order).scatter(0, order, positions)
        return updated.index_select(-2, undo).to(dtype), logdet.sum(dim=(-2, -1))

    def forward(self, x):
        return self._transform(x, 1)

    def inverse(self, y):
        return self._transform(y, -1)
