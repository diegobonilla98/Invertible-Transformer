import math

import torch
from torch import nn
from torch.nn.functional import linear

from src.candidates.overlap_cycle_phase import _complex_conjugate, _complex_product


def _power(value, exponent):
    if exponent == 1:
        return value
    half = _power(value, exponent // 2)
    squared = _complex_product(half, half)
    return _complex_product(squared, value) if exponent % 2 else squared


def _soft_plane(values):
    scale = values.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1)
    reduced = values / scale
    reciprocal = scale.reciprocal()
    normalizer = (reduced.square().sum(dim=-1, keepdim=True) + reciprocal.square()).rsqrt()
    return reduced * normalizer, (reciprocal * normalizer).squeeze(-1)


def _angular(values, center, order, direction):
    softened, tail = _soft_plane(values)
    offset = _complex_product(_complex_conjugate(center), _power(softened, order))
    real, imaginary = (direction * tail[..., None] * offset).unbind(dim=-1)
    power = real.square() + imaginary.square()
    denominator_change = 2 * real + power
    squared = 1 + denominator_change
    if order == 1:
        sine = -2 * (1 + real) * imaginary / squared
        cosine_change = -2 * imaginary.square() / squared
    else:
        norm = squared.sqrt()
        cosine = (1 + real) / norm
        sine = -imaginary / norm
        if order == 4:
            cosine = (0.5 * (1 + cosine)).sqrt()
            sine = sine / (2 * cosine)
        cosine_change = -sine.square() / (1 + cosine)
    x, y = values.unbind(dim=-1)
    change = torch.stack((cosine_change * x - sine * y, sine * x + cosine_change * y), dim=-1)
    return values + change, torch.log1p(-power) - torch.log1p(denominator_change)


def _radial(values, polar, bias, order, direction):
    peak = values.detach().abs().amax(dim=-1)
    large = (peak > 1) | (values.clamp(-1, 1).square().sum(dim=-1) > 1)
    small = torch.where(large[..., None], 0, values)
    small_energy = small.square().sum(dim=-1)
    square = small_energy.pow(order)
    harmonic = (_power(small, order) * polar).sum(dim=-1)
    shift_small = direction * (bias * small_energy.pow(order // 2) + harmonic)
    coefficient = square - 1 + shift_small
    root = (coefficient.square() + 4 * square).sqrt()
    ratio_small = 2 / (root - coefficient)
    change_small = shift_small * ratio_small / (1 + square * ratio_small)
    peak_scale = torch.where(large, peak, 1)
    reduced = values / peak_scale[..., None]
    placeholder = torch.stack((torch.ones_like(peak), torch.zeros_like(peak)), dim=-1)
    reduced = torch.where(large[..., None], reduced, placeholder)
    inverse_norm = reduced.square().sum(dim=-1).rsqrt()
    unit = reduced * inverse_norm[..., None]
    reciprocal = (peak_scale.reciprocal() * inverse_norm).pow(order)
    inverse_square = reciprocal.square()
    shift_large = direction * reciprocal * (bias + (_power(unit, order) * polar).sum(dim=-1))
    alternate = 1 - inverse_square + shift_large
    ratio_large = 0.5 * (alternate + (alternate.square() + 4 * inverse_square).sqrt())
    change_large = shift_large * ratio_large / (ratio_large + inverse_square)
    change = torch.where(large, change_large, change_small)
    log_change = torch.log1p(change)
    radius_increment = (log_change / order).expm1()
    compact = torch.where(large, 1 / (1 + inverse_square), square / (1 + square))
    logdet = (1 + 2 / order) * log_change - torch.log1p(compact * (2 * change + change.square()))
    return values + values * radius_increment[..., None], logdet


def signed_polar_map(values, angular, radial, bias, direction, *, angular_order=1, radial_order=2):
    if values.shape[-1] != 2 or angular.shape[-1] != 2 or radial.shape[-1] != 2:
        raise ValueError("use real two-coordinate vectors for state and circular parameters")
    if direction not in (1, -1) or angular_order not in (1, 2, 4) or radial_order not in (2, 4):
        raise ValueError("use direction ±1, angular order 1, 2 or 4 and radial order 2 or 4")
    if direction == 1:
        state, angular_logdet = _angular(values, angular, angular_order, direction)
        state, radial_logdet = _radial(state, radial, bias, radial_order, direction)
    else:
        state, radial_logdet = _radial(values, radial, bias, radial_order, direction)
        state, angular_logdet = _angular(state, angular, angular_order, direction)
    return state, angular_logdet + radial_logdet


class SignedPolarConditionalTransport(nn.Module):
    def __init__(self, width=8, *, angular_order=1, radial_order=2, angular_limit=.8, radial_limit=.9, shift=0):
        super().__init__()
        if width < 1 or angular_order not in (1, 2, 4) or radial_order not in (2, 4):
            raise ValueError("use a positive controller width and supported harmonic orders")
        if not (0 < angular_limit < 1 and 0 < radial_limit <= 1.5 and isinstance(shift, int)):
            raise ValueError("use bounded positive strengths and an integer matching shift")
        self.angular_order, self.radial_order = angular_order, radial_order
        self.angular_limit, self.radial_limit, self.shift = angular_limit, radial_limit, shift
        self.project = nn.Linear(2, width)
        self.readout = nn.Linear(width, 5)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def _controls(self, source):
        descriptor, _ = _soft_plane(source)
        hidden = linear(descriptor, self.project.weight.to(descriptor).tanh() / math.sqrt(2),
                        self.project.bias.to(descriptor).tanh()).tanh()
        codes = linear(hidden, self.readout.weight.to(hidden).tanh() / math.sqrt(self.readout.in_features),
                       self.readout.bias.to(hidden).tanh()).tanh()
        angular_raw, radial_raw, bias_raw = codes.split((2, 2, 1), dim=-1)
        angular = self.angular_limit * angular_raw * (1 + angular_raw.square().sum(dim=-1, keepdim=True)).rsqrt()
        radial = 0.5 * self.radial_limit * radial_raw * (1 + radial_raw.square().sum(dim=-1, keepdim=True)).rsqrt()
        bias = 0.5 * self.radial_limit * bias_raw.squeeze(-1)
        return angular, radial, bias

    def _transform(self, inputs, direction):
        if inputs.ndim < 2 or inputs.shape[-1] != 2 or not inputs.shape[-2] or not inputs.is_floating_point():
            raise ValueError("expected a nonempty sequence of real two-coordinate token vectors")
        dtype = inputs.dtype
        state = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        count = state.shape[-2] // 2
        if count == 0:
            return inputs, state.new_zeros(inputs.shape[:-2])
        shifted = state.roll(-self.shift, dims=-2) if self.shift else state
        donors, receivers = shifted[..., :2*count, :].unflatten(-2, (count, 2)).unbind(-2)
        angular, radial, bias = self._controls(donors)
        output, logdet = signed_polar_map(receivers, angular, radial, bias, direction,
                                          angular_order=self.angular_order, radial_order=self.radial_order)
        mapped = torch.stack((donors, output), dim=-2).flatten(-3, -2)
        mapped = torch.cat((mapped, shifted[..., 2*count:, :]), dim=-2)
        if self.shift:
            mapped = mapped.roll(self.shift, dims=-2)
        return mapped.to(dtype), logdet.sum(dim=-1)

    def forward(self, inputs):
        return self._transform(inputs, 1)

    def inverse(self, outputs):
        return self._transform(outputs, -1)
