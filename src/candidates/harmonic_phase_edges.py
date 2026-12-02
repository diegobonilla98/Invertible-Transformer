import math

import torch
from torch import nn
from torch.nn.functional import linear

from src.candidates.attention_kernel import signed_factor_attention
from src.candidates.periodic_mobius import radius_statistics, scaled_plane


def matching_order(positions, topology, level):
    length = positions.numel()
    if topology == "adjacent":
        return positions.roll(-level % length), length // 2
    stride = 1 << level
    blocks, remainder = divmod(length, 2 * stride)
    overlap = max(remainder - stride, 0)
    count = blocks * stride + overlap
    offsets = positions[:count]
    left = (offsets // stride) * (2 * stride) + offsets % stride
    pairs = torch.stack((left, left + stride), dim=-1).flatten()
    remainder_start = blocks * 2 * stride
    unpaired = torch.cat((positions[remainder_start + overlap:remainder_start + min(stride, remainder)],
                          positions[remainder_start + stride + overlap:]))
    return torch.cat((pairs, unpaired)), count


def unit_direction(value):
    real, imag, squared, _ = scaled_plane(*value.unbind(-1))
    present = squared > 0
    scale = torch.where(present, squared, 1).rsqrt()
    return torch.where(present, real * scale, 1), imag * scale


def rotation_increment(value, cosine, sine):
    real, imag = value.unbind(-1)
    return value + torch.stack((cosine * real - sine * imag, sine * real + cosine * imag), dim=-1)


def harmonic_edge(left, right, amplitude, order, coupling=False):
    x, y = unit_direction(left)
    p, q = unit_direction(right)
    real, imag = x * p + y * q, y * p - x * q
    if order == 2:
        real, imag = real.square() - imag.square(), 2 * real * imag
    a, b = amplitude.unbind(-1)
    dx, dy = 1 + a * real + b * imag, a * imag - b * real
    squared = dx.square() + dy.square()
    magnitude = squared.sqrt()
    if coupling and order == 1:
        cosine = -2 * dy.square() / squared
        sine = -2 * dx * dy / squared
    elif coupling or order == 1:
        cosine = -dy.square() / (magnitude * (magnitude + dx))
        sine = -dy / magnitude
    else:
        half_cosine = (0.5 * (1 + dx / magnitude)).sqrt()
        sine = -dy / (2 * magnitude * half_cosine)
        cosine = -sine.square() / (1 + half_cosine)
    transformed_left = rotation_increment(left, cosine, sine)
    transformed_right = right if coupling else rotation_increment(right, cosine, -sine)
    determinant = torch.log1p(-(a.square() + b.square())) - squared.log()
    return transformed_left, transformed_right, determinant


class HarmonicPhaseEdges(nn.Module):
    def __init__(self, *, level=0, topology="butterfly", order=2, heads=2, width=5, limit=0.86,
                 conditioning="attention", coupling=False):
        super().__init__()
        if not isinstance(level, int) or level < 0 or topology not in ("adjacent", "butterfly"):
            raise ValueError("use a nonnegative layer index and a supported matching")
        if order not in (1, 2) or heads < 1 or width < 1 or not 0 < limit < 1:
            raise ValueError("use harmonic one or two, positive widths and an amplitude limit in (0, 1)")
        if conditioning not in ("attention", "local", "pooled"):
            raise ValueError("unsupported phase conditioner")
        self.level, self.topology, self.order = level, topology, order
        self.heads, self.width, self.limit = heads, width, limit
        self.conditioning, self.coupling = conditioning, coupling
        self.project = nn.Linear(2, 3 * heads * width)
        self.output = nn.Linear(heads * width + 2, 2)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def _amplitudes(self, left, right, radius_guard):
        e_left, g_left = radius_statistics(*left.unbind(-1))
        e_right, g_right = radius_statistics(*right.unbind(-1))
        desc = torch.stack((e_left, e_right), dim=-1)
        weights = self.project.weight.to(desc).tanh() / math.sqrt(2)
        fields = linear(desc, weights, self.project.bias.to(desc).tanh()).tanh()
        parts = fields.unflatten(-1, (3, self.heads, self.width)).unbind(-3)
        query, key, value = (part.transpose(-3, -2) for part in parts)
        if self.conditioning == "local":
            context = (query + key + value) / 3
        else:
            if self.conditioning == "pooled":
                query = query.mean(dim=-2, keepdim=True).expand_as(query)
            context = signed_factor_attention(query, key, value)
        context = context.transpose(-3, -2).flatten(-2)
        signal = torch.cat((context, desc), dim=-1)
        bound = 3 * self.output.weight.to(signal).tanh() / math.sqrt(self.output.in_features)
        raw = linear(signal, bound, 3 * self.output.bias.to(signal).tanh())
        amplitude = raw / (1 + raw.square().sum(dim=-1, keepdim=True)).sqrt()
        return (self.limit * g_left * g_right * radius_guard)[..., None] * amplitude

    def _transform(self, inputs, direction, radius_guard):
        if inputs.ndim < 2 or inputs.shape[-1] != 2 or inputs.shape[-2] < 1:
            raise ValueError("expected nonempty complex token planes in (..., N, 2) layout")
        dtype = inputs.dtype
        state = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        positions = torch.arange(state.shape[-2], device=state.device)
        order, count = matching_order(positions, self.topology, self.level)
        if count == 0:
            return inputs, state.new_zeros(state.shape[:-2])
        selected = state.index_select(-2, order)
        left, right = selected[..., :2 * count, :].unflatten(-2, (count, 2)).unbind(-2)
        amplitude = self._amplitudes(left, right, radius_guard)
        left, right, logdet = harmonic_edge(left, right, direction * amplitude, self.order, self.coupling)
        paired = torch.stack((left, right), dim=-2).flatten(-3, -2)
        updated = torch.cat((paired, selected[..., 2 * count:, :]), dim=-2)
        undo = torch.empty_like(order).scatter(0, order, positions)
        return updated.index_select(-2, undo).to(dtype), logdet.sum(dim=-1)

    def forward(self, x):
        return self._transform(x, 1, 1.0)

    def inverse(self, y):
        return self._transform(y, -1, 1.0)
