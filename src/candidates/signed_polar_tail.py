import torch

from src.candidates.signed_polar_context import _angular, _power


def _rational_geometry(values, radial, baseline, denominator, order):
    peak = values.detach().abs().amax(dim=-1)
    large = (peak > 1) | (values.clamp(-1, 1).square().sum(dim=-1) > 1)
    small = torch.where(large[..., None], 0, values)
    power = small.square().sum(dim=-1).pow(order // 2)
    projection = (_power(small, order) * radial).sum(dim=-1)
    scale = torch.where(large, peak, 1)
    reduced = values / scale[..., None]
    placeholder = torch.stack((torch.ones_like(peak), torch.zeros_like(peak)), dim=-1)
    reduced = torch.where(large[..., None], reduced, placeholder)
    reciprocal_norm = reduced.square().sum(dim=-1).rsqrt()
    inverse_power = (scale.reciprocal() * reciprocal_norm).pow(order)
    unit = reduced * reciprocal_norm[..., None]
    small_coeff = baseline * power + projection
    large_coeff = baseline + (_power(unit, order) * radial).sum(dim=-1)
    return large, power, inverse_power, small_coeff, large_coeff, denominator


def _rational_forward(values, radial, baseline, denominator, order):
    large, power, inverse_power, small_coeff, large_coeff, denominator = _rational_geometry(
        values, radial, baseline, denominator, order)
    small_fraction = 1 / (1 + denominator * power)
    large_fraction = 1 / (inverse_power + denominator)
    difference = torch.where(large, (large_coeff - denominator) * large_fraction,
                             (small_coeff - denominator * power) * small_fraction)
    tail = torch.where(large, inverse_power * large_fraction, small_fraction)
    log_change = torch.log1p(difference)
    determinant = (2 / order) * log_change + torch.log1p(tail * difference / (1 + difference))
    return values + values * (log_change / order).expm1()[..., None], determinant


def _rational_inverse(values, radial, baseline, denominator, order):
    large, power, inverse_power, small_coeff, large_coeff, denominator = _rational_geometry(
        values, radial, baseline, denominator, order)
    small_term = 1 - denominator * power
    large_term = denominator - inverse_power
    small_ratio = 2 / ((small_term.square() + 4 * small_coeff).sqrt() + small_term)
    large_ratio = ((large_term.square() + 4 * large_coeff * inverse_power).sqrt() + large_term) / (2 * large_coeff)
    small_difference = (denominator * power - small_coeff) * small_ratio / (1 + small_coeff * small_ratio)
    large_difference = (denominator - large_coeff) * large_ratio / (inverse_power + large_coeff * large_ratio)
    difference = torch.where(large, large_difference, small_difference)
    tail = torch.where(large, inverse_power / (inverse_power + denominator * large_ratio),
                       1 / (1 + denominator * small_ratio * power))
    log_change = torch.log1p(difference)
    determinant = (2 / order) * log_change - torch.log1p(-tail * difference)
    return values + values * (log_change / order).expm1()[..., None], determinant


def signed_polar_tail_map(values, angular, radial, baseline, denominator, direction, *, angular_order=1, radial_order=2):
    if values.shape[-1] != 2 or angular.shape[-1] != 2 or radial.shape[-1] != 2:
        raise ValueError("use real two-coordinate vectors for state and circular parameters")
    if direction not in (1, -1) or angular_order not in (1, 2, 4) or radial_order not in (2, 4):
        raise ValueError("use direction ±1, angular order 1, 2 or 4 and radial order 2 or 4")
    if direction == 1:
        state, angular_logdet = _angular(values, angular, angular_order, direction)
        state, radial_logdet = _rational_forward(state, radial, baseline, denominator, radial_order)
    else:
        state, radial_logdet = _rational_inverse(values, radial, baseline, denominator, radial_order)
        state, angular_logdet = _angular(state, angular, angular_order, direction)
    return state, angular_logdet + radial_logdet
