import math

import torch
from torch import nn

from src.candidates.grouped_moving_fibre_spline import GroupedMovingFibreSpline


def quadratic_spline_displacement(values, logits, gate, bound, max_deviation, direction):
    bins = logits.shape[-1] + 1
    step = (bound / bins) * 2
    fixed_knots = torch.linspace(-1, 1, bins + 1, dtype=values.dtype, device=values.device) * bound
    responses = logits.tanh()
    inner = (0.5 * max_deviation) * gate * (responses - responses.mean(dim=-1, keepdim=True))
    endpoints = torch.zeros_like(inner[..., :1])
    deviations = torch.cat((endpoints, inner, endpoints), dim=-1)
    integrated = 0.5 * step * (deviations[..., :-1] + deviations[..., 1:]).cumsum(dim=-1)
    shifts = torch.cat((endpoints, integrated[..., :-1], endpoints), dim=-1)
    inside = values.abs() < bound
    clipped = values.clamp(-bound, bound)[..., None]
    if direction == 1:
        left = (bins * (0.5 + 0.5 * (clipped / bound))).long().clamp(0, bins - 1)
        anchor = fixed_knots[left]
    else:
        knots = fixed_knots + shifts
        left = (torch.searchsorted(knots, clipped, right=True) - 1).clamp(0, bins - 1)
        anchor = knots.gather(-1, left)
    low = deviations.gather(-1, left)
    increment = deviations.gather(-1, left + 1) - low
    normalized = (clipped - anchor) / step
    if direction == 1:
        fraction = normalized
    else:
        left_slope = 1 + low
        right_slope = 1 + low + increment
        output_fraction = (2 * normalized / (left_slope + right_slope)).clamp(0, 1)
        root = torch.lerp(left_slope.square(), right_slope.square(), output_fraction).sqrt()
        fraction = 2 * normalized / (left_slope + root)
    change = shifts.gather(-1, left) + step * fraction * (low + 0.5 * increment * fraction)
    logdet = torch.log1p(low + increment * fraction)
    return torch.where(inside[..., None], direction * change, 0), torch.where(inside[..., None], direction * logdet, 0)


class GroupedQuadraticFibre(GroupedMovingFibreSpline):
    def __init__(self, features, group_size=4, bins=8, bound=3.0, width=8, positional=True, mean_query=False,
                 heads=2, initial_a=1.0, log_bound=0.9, max_deviation=0.8):
        if bins < 3 or not math.isfinite(max_deviation) or not 0 < max_deviation < 1:
            raise ValueError("a nontrivial quadratic table needs at least three bins and a deviation bound in (0, 1)")
        super().__init__(features, group_size, bins, bound, width, positional, mean_query, heads, initial_a, log_bound)
        self.max_deviation = max_deviation
        if features > 1:
            del self.log_widths
            del self.log_heights
            self.readout = nn.Linear(heads * width, bins - 1, bias=False)
            nn.init.zeros_(self.readout.weight)

    def _spline_displacement(self, values, offsets, gate, direction):
        logits = self.log_derivatives.to(values) + offsets
        return quadratic_spline_displacement(values, logits, gate, self.bound, self.max_deviation, direction)
