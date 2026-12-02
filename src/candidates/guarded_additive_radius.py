import math

import torch
from torch import nn
from torch.nn.functional import linear

from src.candidates.attention_kernel import bounded_attention, two_harmonics


class GuardedAdditiveRadius(nn.Module):
    def __init__(
        self, features, heads=2, width=8, inner=0.5, threshold=1.0, transition=1.0, limit=0.35,
        positional=False, shift=0,
    ):
        super().__init__()
        if features < 1 or heads < 1 or width < 1:
            raise ValueError("features and attention dimensions must be positive")
        if not (0 < inner < threshold < math.inf and 0 < 2 * limit < transition < math.inf):
            raise ValueError("choose a positive finite guard interval and a gain limit below half the transition width")
        if not isinstance(shift, int):
            raise ValueError("shift must be an integer")
        self.features = features
        self.heads = heads
        self.width = width
        self.inner = inner
        self.threshold = threshold
        self.transition = transition
        self.limit = limit
        self.positional = positional
        self.shift = shift
        self.project = nn.Linear(2 * features + 1 + (4 if positional else 0), 3 * heads * width)
        self.readout = nn.Linear(heads * width, 1)
        nn.init.zeros_(self.readout.bias)

    def _polar(self, pairs):
        peak = pairs.detach().abs().amax(dim=-1, keepdim=True)
        present = peak > self.inner / math.sqrt(2 * self.features)
        scaled = torch.where(present, pairs, 0) / torch.where(present, peak, 1)
        length = torch.where(present, scaled.square().sum(dim=-1, keepdim=True), 1).sqrt()
        return torch.where(present, length * peak, 0).squeeze(-1), scaled / length

    @staticmethod
    def _linear(values, layer):
        return linear(values, layer.weight.to(values).tanh() / math.sqrt(layer.in_features), layer.bias.to(values))

    def _gains(self, radius, directions):
        guard = ((radius - self.inner) / (self.threshold - self.inner)).clamp(0, 1)
        guard = guard.square() * (3 - 2 * guard)
        signature = torch.cat((guard[..., None] * directions, guard[..., None]), dim=-1)
        if self.positional:
            signature = torch.cat((signature, two_harmonics(signature)), dim=-1)
        projected = self._linear(signature, self.project).tanh().unflatten(-1, (3, self.heads, self.width))
        query, key, value = (part.transpose(-3, -2) for part in projected.unbind(dim=-3))
        attended = bounded_attention(query, key, value, "linear").transpose(-3, -2).flatten(-2)
        return self.limit * self._linear(attended, self.readout).squeeze(-1).tanh()

    def _inverse_coordinate(self, radius, ratio):
        observed = (radius - self.threshold) / self.transition
        midpoint = 0.5 * (1 + ratio)
        left = observed <= midpoint
        distance = torch.where(left, observed, 1 + ratio - observed).clamp_min(0)
        progress = (distance / midpoint).clamp(0, 1)
        slope = (1 + 2 * ratio).square()
        radical = torch.lerp(torch.ones_like(slope), slope, progress).sqrt()
        fraction = 2 * distance / (1 + radical)
        return torch.where(left, fraction, 1 - fraction)

    def _transform(self, inputs, sign):
        if inputs.ndim < 2 or inputs.shape[-1] != self.features or inputs.shape[-2] < 1:
            raise ValueError("expected a nonempty sequence with the configured feature count")
        dtype = inputs.dtype
        x = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        if x.dtype == torch.float32 and 1 - 2 * self.limit / self.transition < 64 * torch.finfo(torch.float32).eps:
            x = x.double()
        if x.shape[-2] == 1:
            return inputs, x.new_zeros(x.shape[:-2])
        shifted = x.roll(-self.shift, dims=-2) if self.shift else x
        paired = shifted.shape[-2] - shifted.shape[-2] % 2
        pairs = shifted[..., :paired, :].unflatten(-2, (paired // 2, 2)).flatten(-2)
        radius, directions = self._polar(pairs)
        gain = self._gains(radius, directions)
        ratio = gain / self.transition
        coordinate = ((radius - self.threshold) / self.transition).clamp(0, 1) if sign == 1 else self._inverse_coordinate(radius, ratio)
        ramp = torch.where(coordinate <= 0.5, 2 * coordinate.square(), 1 - 2 * (1 - coordinate).square())
        ramp_slope = 4 * torch.minimum(coordinate, 1 - coordinate)
        displacement = sign * gain * ramp
        mapped = (pairs + displacement[..., None] * directions).unflatten(-1, (2, self.features)).flatten(-3, -2)
        if paired != shifted.shape[-2]:
            mapped = torch.cat((mapped, shifted[..., -1:, :]), dim=-2)
        if self.shift:
            mapped = mapped.roll(self.shift, dims=-2)
        radial_ratio = displacement / torch.where(radius > self.threshold, radius, 1)
        logdet = (2 * self.features - 1) * torch.log1p(radial_ratio) + sign * torch.log1p(ratio * ramp_slope)
        return mapped.to(dtype), logdet.sum(dim=-1)

    def forward(self, x):
        return self._transform(x, 1)

    def inverse(self, y):
        return self._transform(y, -1)
