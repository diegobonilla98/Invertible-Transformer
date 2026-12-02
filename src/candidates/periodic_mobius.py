import math

import torch
from torch import nn
from torch.nn.functional import linear

from src.candidates.attention_kernel import signed_factor_attention, two_harmonics


def scaled_plane(left, right):
    scale = torch.maximum(left.detach().abs(), right.detach().abs()).clamp_min(1)
    left, right = left / scale, right / scale
    squared = left.square() + right.square()
    return left, right, squared, scale.reciprocal().square()


def radius_statistics(left, right):
    _, _, squared, inverse_scale = scaled_plane(left, right)
    total = inverse_scale + squared
    energy = squared / total
    return energy, 4 * energy * (inverse_scale / total)


def phase_plane(left, right, amplitude, order):
    unit_real, unit_imag, squared, _ = scaled_plane(left, right)
    present = squared > 0
    denominator = torch.where(present, squared, 1).rsqrt()
    unit_real = torch.where(present, unit_real * denominator, 1)
    unit_imag = unit_imag * denominator
    if order == 2:
        unit_real, unit_imag = unit_real.square() - unit_imag.square(), 2 * unit_real * unit_imag
    amp_real, amp_imag = amplitude.unbind(-1)
    dx = 1 + amp_real * unit_real + amp_imag * unit_imag
    dy = amp_real * unit_imag - amp_imag * unit_real
    magnitude_squared = dx.square() + dy.square()
    if order == 1:
        cosine_minus_one = -2 * dy.square() / magnitude_squared
        sine = -2 * dx * dy / magnitude_squared
    else:
        magnitude = magnitude_squared.sqrt()
        cosine_minus_one = -dy.square() / (magnitude * (magnitude + dx))
        sine = -dy / magnitude
    mapped_left = left + (cosine_minus_one * left - sine * right)
    mapped_right = right + (sine * left + cosine_minus_one * right)
    logdet = torch.log1p(-(amp_real.square() + amp_imag.square())) - magnitude_squared.log()
    return mapped_left, mapped_right, logdet


class PeriodicMobius(nn.Module):
    def __init__(self, features, orders=(1, 2), heads=2, width=5, limit=0.85, positional=False, shift=0,
                 readout_scale=1.0, mean_query=False):
        super().__init__()
        if features < 1 or heads < 1 or width < 1 or not orders or set(orders) - {1, 2} or not 0 < limit < 1:
            raise ValueError("use positive dimensions, harmonic orders one or two and an amplitude limit in (0, 1)")
        if not isinstance(shift, int) or not 0 <= readout_scale < math.inf:
            raise ValueError("use integer shift and finite nonnegative readout scale")
        self.features, self.orders, self.heads, self.width = features, tuple(orders), heads, width
        self.limit, self.positional, self.shift, self.readout_scale = limit, positional, shift, readout_scale
        self.mean_query = mean_query
        self.project = nn.Linear(features + (4 if positional else 0), 3 * heads * width)
        self.readout = nn.Linear(heads * width, features * len(orders) * 2, bias=False)
        self.base = nn.Parameter(torch.zeros(features, len(orders), 2))
        nn.init.zeros_(self.readout.weight)

    def amplitudes(self, energies, receiver):
        signature = torch.cat((energies, two_harmonics(energies)), dim=-1) if self.positional else energies
        weights = self.project.weight.to(signature).tanh() / math.sqrt(self.project.in_features)
        features = linear(signature, weights, self.project.bias.to(signature).tanh()).tanh()
        fields = features.unflatten(-1, (3, self.heads, self.width)).unbind(-3)
        query, key, value = (field.transpose(-3, -2) for field in fields)
        if self.mean_query:
            query = query.mean(dim=-2, keepdim=True).expand_as(query)
        context = signed_factor_attention(query, key, value).transpose(-3, -2).flatten(-2)
        readout_gain = self.readout_scale / math.sqrt(self.features * self.heads * self.width)
        offsets = linear(context, self.readout.weight.to(context).tanh() * readout_gain)
        raw = offsets.unflatten(-1, (self.features, len(self.orders), 2)) + self.base.to(offsets)
        scale = raw.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1)
        scaled = raw / scale
        bounded = scaled / (scale.reciprocal().square() + scaled.square().sum(dim=-1, keepdim=True)).sqrt()
        return (self.limit * receiver[..., None, None]) * bounded

    def _transform(self, inputs, direction):
        dtype = inputs.dtype
        x = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        if x.ndim < 2 or x.shape[-2] < 1 or x.shape[-1] != self.features:
            raise ValueError("expected nonempty tokens and configured feature dimension")
        if x.shape[-2] == 1:
            return inputs, x.new_zeros(x.shape[:-2])
        shifted = x.roll(-self.shift, dims=-2) if self.shift else x
        paired = shifted.shape[-2] - shifted.shape[-2] % 2
        left, right = shifted[..., :paired, :].unflatten(-2, (paired // 2, 2)).unbind(-2)
        energy, receiver = radius_statistics(left, right)
        amplitude = self.amplitudes(energy, receiver)
        indices = range(len(self.orders)) if direction == 1 else reversed(range(len(self.orders)))
        logdet = x.new_zeros(x.shape[:-2])
        for index in indices:
            left, right, angular_logdet = phase_plane(left, right, direction * amplitude[..., index, :],
                                                      self.orders[index])
            logdet = logdet + angular_logdet.sum(dim=(-2, -1))
        mapped = torch.stack((left, right), dim=-2).flatten(-3, -2)
        if paired != shifted.shape[-2]:
            mapped = torch.cat((mapped, shifted[..., -1:, :]), dim=-2)
        if self.shift:
            mapped = mapped.roll(self.shift, dims=-2)
        return mapped.to(dtype), logdet

    def forward(self, x):
        return self._transform(x, 1)

    def inverse(self, y):
        return self._transform(y, -1)
