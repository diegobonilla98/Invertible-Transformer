import math

import torch
from torch import nn

from src.architectures.fit import FeatureTransport


class SplineTransport(nn.Module):
    def __init__(self, features, bins=8, bound=3.0):
        super().__init__()
        if features < 1 or bins < 2 or not math.isfinite(bound) or bound <= 0:
            raise ValueError("features and bound must be positive and bins must be at least two")
        self.features = features
        self.bins = bins
        self.bound = bound
        self.log_widths = nn.Parameter(torch.zeros(features, bins))
        self.log_heights = nn.Parameter(torch.zeros(features, bins))
        self.log_derivatives = nn.Parameter(torch.zeros(features, bins - 1))

    def _knots(self, logits):
        probabilities = (3 * (logits / 3).tanh()).softmax(dim=-1)
        fractions = 0.84 * probabilities + 0.16 / self.bins
        interior = self.bound * (2 * fractions.cumsum(dim=-1)[:, :-1] - 1)
        edge = logits.new_full((self.features, 1), self.bound)
        return torch.cat((-edge, interior, edge), dim=-1)

    def _warp(self, x, direction):
        if x.ndim < 2 or x.shape[-1] != self.features:
            raise ValueError("expected a token axis and the configured number of features")
        x_knots = self._knots(self.log_widths.to(x))
        y_knots = self._knots(self.log_heights.to(x))
        inner = torch.exp(2 * (self.log_derivatives.to(x) / 2).tanh())
        edge = torch.ones_like(inner[:, :1])
        derivative = torch.cat((edge, inner, edge), dim=-1)

        values = x.reshape(-1, self.features).mT.contiguous()
        inside = values.abs() <= self.bound
        clipped = values.clamp(-self.bound, self.bound)
        knots = x_knots if direction == 1 else y_knots
        right = torch.searchsorted(knots, clipped, right=True).clamp(1, self.bins)
        left = right - 1

        x_left, x_right = x_knots.gather(1, left), x_knots.gather(1, right)
        y_left, y_right = y_knots.gather(1, left), y_knots.gather(1, right)
        derivative_left = derivative.gather(1, left)
        derivative_right = derivative.gather(1, right)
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
        if direction == 1:
            mapped_fraction = (slope * fraction_squared + derivative_left * cross) / denominator
            mapped_complement = (slope * complement_squared + derivative_right * cross) / denominator
            mapped = torch.where(fraction <= 0.5, y_left + height * mapped_fraction, y_right - height * mapped_complement)
        else:
            mapped = torch.where(fraction <= 0.5, x_left + width * fraction, x_right - width * complement)

        derivative_weight = derivative_right * fraction_squared + 2 * slope * cross + derivative_left * complement_squared
        point_logdet = 2 * slope.log() + derivative_weight.log() - 2 * denominator.log()
        point_logdet = torch.where(inside, direction * point_logdet, 0)
        mapped = torch.where(inside, mapped, values).mT.reshape(x.shape)
        return mapped, point_logdet.mT.reshape(x.shape).sum(dim=(-2, -1))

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
    def __init__(self, features, bins=8, bound=3.0):
        super().__init__(features)
        del self.shape
        self.spline = SplineTransport(features, bins=bins, bound=bound)

    def _warp(self, x, direction):
        return self.spline._warp(x, direction)
