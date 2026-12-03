import torch

from src.candidates.grouped_quadratic_fibre import quadratic_spline_displacement


def unclipped_quadratic_displacement(values, logits, gate, bound, max_deviation, direction):
    if direction == 1:
        return quadratic_spline_displacement(values, logits, gate, bound, max_deviation, direction)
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
    knots = fixed_knots + shifts
    left = (torch.searchsorted(knots, clipped, right=True) - 1).clamp(0, bins - 1)
    low = deviations.gather(-1, left)
    increment = deviations.gather(-1, left + 1) - low
    normalized = (clipped - knots.gather(-1, left)) / step
    left_slope = 1 + low
    right_slope = left_slope + increment
    output_fraction = 2 * normalized / (left_slope + right_slope)
    root = torch.lerp(left_slope.square(), right_slope.square(), output_fraction).sqrt()
    fraction = 2 * normalized / (left_slope + root)
    change = shifts.gather(-1, left) + step * fraction * (low + 0.5 * increment * fraction)
    logdet = torch.log1p(low + increment * fraction)
    return torch.where(inside[..., None], -change, 0), torch.where(inside[..., None], -logdet, 0)
