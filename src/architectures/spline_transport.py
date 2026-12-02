import math

import torch
from torch import nn

from src.architectures.fit import FeatureTransport


def spline_knots(logits, bound, gate=None):
    bounded = 3 * (logits / 3).tanh()
    if gate is not None:
        bounded = bounded * gate
    probabilities = bounded.softmax(dim=-1)
    fractions = 0.84 * probabilities + 0.16 / logits.shape[-1]
    interior = bound * (2 * fractions.cumsum(dim=-1)[..., :-1] - 1)
    edge = interior.new_full((*interior.shape[:-1], 1), bound)
    return torch.cat((-edge, interior, edge), dim=-1)


def spline_derivatives(logits, gate=None):
    bounded = 2 * (logits / 2).tanh()
    if gate is not None:
        bounded = bounded * gate
    inner = bounded.exp()
    edge = torch.ones_like(inner[..., :1])
    return torch.cat((edge, inner, edge), dim=-1)


def rational_quadratic_spline(values, x_knots, y_knots, derivatives, bound, direction, displacement=False):
    inside = values.abs() <= bound
    clipped = values.clamp(-bound, bound)
    knots = x_knots if direction == 1 else y_knots
    right = torch.searchsorted(knots, clipped, right=True).clamp(1, knots.shape[-1] - 1)
    left = right - 1

    x_left, x_right = x_knots.gather(-1, left), x_knots.gather(-1, right)
    y_left, y_right = y_knots.gather(-1, left), y_knots.gather(-1, right)
    derivative_left = derivatives.gather(-1, left)
    derivative_right = derivatives.gather(-1, right)
    width = x_right - x_left
    height = y_right - y_left
    slope = height / width

    if direction == 1:
        fraction = (clipped - x_left) / width
        complement = (x_right - clipped) / width
    else:
        output_fraction = (clipped - y_left) / height
        output_complement = (y_right - clipped) / height
        middle = derivative_left * output_complement - derivative_right * output_fraction
        discriminant = middle.square() + 4 * slope.square() * output_fraction * output_complement
        root = torch.sqrt(discriminant)
        numerator = torch.where(middle >= 0, 2 * slope * output_fraction, root - middle)
        remainder = torch.where(middle >= 0, root + middle, 2 * slope * output_complement)
        fraction = numerator / (numerator + remainder)
        complement = remainder / (numerator + remainder)

    fraction_squared = fraction.square()
    complement_squared = complement.square()
    cross = fraction * complement
    denominator = slope * (fraction_squared + complement_squared) + (derivative_left + derivative_right) * cross
    if displacement:
        fraction_shift = cross * ((derivative_left - slope) * complement + (slope - derivative_right) * fraction)
        delta = (y_left - x_left) + (height - width) * fraction + height * fraction_shift / denominator
        numerator_shift = ((derivative_right - 1) * fraction_squared
                           + 2 * (slope - 1) * cross + (derivative_left - 1) * complement_squared)
        denominator_shift = ((derivative_left - slope) + (derivative_right - slope)) * cross / slope
        point_logdet = torch.log1p(numerator_shift) - 2 * torch.log1p(denominator_shift)
        return torch.where(inside, direction * delta, 0), torch.where(inside, direction * point_logdet, 0)
    if direction == 1:
        mapped_fraction = (slope * fraction_squared + derivative_left * cross) / denominator
        mapped_complement = (slope * complement_squared + derivative_right * cross) / denominator
        mapped = torch.where(fraction <= 0.5, y_left + height * mapped_fraction, y_right - height * mapped_complement)
    else:
        mapped = torch.where(fraction <= 0.5, x_left + width * fraction, x_right - width * complement)

    derivative_weight = derivative_right * fraction_squared + 2 * slope * cross + derivative_left * complement_squared
    point_logdet = 2 * slope.log() + derivative_weight.log() - 2 * denominator.log()
    return torch.where(inside, mapped, values), torch.where(inside, direction * point_logdet, 0)


class SplineTransport(nn.Module):
    def __init__(self, features, bins=8, bound=3.0, knot_builder=spline_knots,
                 evaluator=rational_quadratic_spline):
        super().__init__()
        if features < 1 or bins < 2 or not math.isfinite(bound) or bound <= 0:
            raise ValueError("features and bound must be positive and bins must be at least two")
        self.features = features
        self.bins = bins
        self.bound = bound
        self.knot_builder = knot_builder
        self.evaluator = evaluator
        self.log_widths = nn.Parameter(torch.zeros(features, bins))
        self.log_heights = nn.Parameter(torch.zeros(features, bins))
        self.log_derivatives = nn.Parameter(torch.zeros(features, bins - 1))

    def _knots(self, logits):
        return self.knot_builder(logits, self.bound)

    def _warp(self, x, direction):
        if x.ndim < 2 or x.shape[-1] != self.features:
            raise ValueError("expected a token axis and the configured number of features")
        x_knots = self._knots(self.log_widths.to(x))
        y_knots = self._knots(self.log_heights.to(x))
        derivatives = spline_derivatives(self.log_derivatives.to(x))
        values = x.reshape(-1, self.features).mT.contiguous()
        mapped, point_logdet = self.evaluator(values, x_knots, y_knots, derivatives, self.bound, direction)
        return mapped.mT.reshape(x.shape), point_logdet.mT.reshape(x.shape).sum(dim=(-2, -1))

    def _transform(self, inputs, direction):
        dtype = inputs.dtype
        x = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        y, logdet = self._warp(x, direction)
        return y.to(dtype), logdet

    def forward(self, x):
        return self._transform(x, 1)

    def inverse(self, y):
        return self._transform(y, -1)


class SplineFeatureTransport(FeatureTransport):
    def __init__(self, features, bins=8, bound=3.0, knot_builder=spline_knots):
        super().__init__(features)
        del self.shape
        self.spline = SplineTransport(features, bins=bins, bound=bound, knot_builder=knot_builder)

    def _warp(self, x, direction):
        return self.spline._warp(x, direction)
