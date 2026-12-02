import math

import torch
from torch import nn

from src.architectures.spline_transport import rational_quadratic_spline, spline_derivatives, spline_knots


class MovingFibreSpline(nn.Module):
    def __init__(self, features, bins=8, bound=3.0, initial_a=1.0, log_bound=0.9):
        super().__init__()
        if features < 1 or bins < 2 or not math.isfinite(bound) or bound <= 0:
            raise ValueError("features and bound must be positive and bins must be at least two")
        if not math.isfinite(initial_a) or initial_a <= 0 or not math.isfinite(log_bound) or log_bound <= 0:
            raise ValueError("the radial scale and log bound must be positive finite scalars")
        log_shape = math.log(initial_a) / log_bound
        if abs(log_shape) >= 1:
            raise ValueError("the initial radial scale must lie strictly inside the configured bound")
        self.features = features
        self.bound = bound
        self.log_bound = log_bound
        self.shape = nn.Parameter(torch.tensor(math.atanh(log_shape)))
        if features > 1:
            self.log_widths = nn.Parameter(torch.zeros(features - 1, bins))
            self.log_heights = nn.Parameter(torch.zeros(features - 1, bins))
            self.log_derivatives = nn.Parameter(torch.zeros(features - 1, bins - 1))

    @staticmethod
    def _binary_scale(peak):
        _, exponent = torch.frexp(peak)
        scale = torch.ldexp(torch.ones_like(peak), exponent - 1)
        return torch.where(peak > 0, scale, 1)

    def _radial(self, projected, direction):
        peak = projected.detach().abs().amax(dim=-1, keepdim=True)
        nonzero = peak > 0
        read_scale = self._binary_scale(peak)
        scaled = projected / read_scale
        angle_square = scaled.square().sum(dim=-1, keepdim=True)
        angle_inverse_length = torch.where(nonzero, angle_square, 1).rsqrt()
        scale = read_scale.clamp_min(1)
        energy = angle_square * (read_scale / scale).square()
        reciprocal_square = scale.reciprocal().square()
        denominator = energy + reciprocal_square
        fraction = energy / denominator
        complement = reciprocal_square / denominator
        gamma = (self.log_bound * self.shape.to(projected).tanh()).expm1()
        if direction == 1:
            delta = gamma * fraction
            derivative_part = gamma * fraction * complement / (1 + delta)
            stretch = (1 + delta).sqrt()
        else:
            root = (1 + 4 * gamma * fraction * complement).sqrt()
            delta = 2 * gamma * fraction / (1 + root)
            derivative_part = 4 * gamma * fraction * complement / (1 + root).square()
            stretch = (1 + delta).rsqrt()
            energy = energy / (1 + delta)
        logdet = direction * (0.5 * projected.shape[-1] * torch.log1p(delta) + torch.log1p(derivative_part))
        return projected * stretch, logdet.squeeze(-1), scaled, angle_inverse_length, scale, energy, nonzero

    def _companions(self, x, probe, inverse_length, probe_scale, radius_square, has_probe, direction):
        unit = probe * inverse_length
        column_scale = self._binary_scale(x.detach().abs().amax(dim=-2).clamp_min(1))
        reduced = x / column_scale[..., None, :]
        coefficient = (probe[..., :, None] * reduced).sum(dim=-2) * inverse_length
        inverse_column_scale = column_scale.reciprocal()
        active = has_probe & (coefficient.abs() <= self.bound * inverse_column_scale)
        values = torch.where(active, coefficient, 0) * column_scale
        residual = reduced - unit[..., :, None] * coefficient[..., None, :]
        residual_square = residual.square().sum(dim=-2)
        common_scale = torch.maximum(probe_scale, column_scale)
        scaled_radius_square = (probe_scale / common_scale).square() * radius_square
        scaled_residual_square = (column_scale / common_scale).square() * residual_square
        denominator = common_scale.reciprocal().square() + scaled_radius_square + scaled_residual_square
        gate = torch.where(active, scaled_radius_square / torch.where(active, denominator, 1), 0)[..., None]
        x_knots = spline_knots(self.log_widths.to(x), self.bound, gate=gate)
        y_knots = spline_knots(self.log_heights.to(x), self.bound, gate=gate)
        derivatives = spline_derivatives(self.log_derivatives.to(x), gate=gate)
        change, logdet = rational_quadratic_spline(
            values[..., None], x_knots, y_knots, derivatives, self.bound, direction, displacement=True
        )
        displacement = torch.where(active, change[..., 0], 0)
        logdet = torch.where(active, logdet[..., 0], 0).sum(dim=-1)
        return x + unit[..., :, None] * displacement[..., None, :], logdet

    def _transform(self, inputs, direction):
        if inputs.ndim < 2 or inputs.shape[-2] < 1 or inputs.shape[-1] != self.features:
            raise ValueError("expected nonempty token matrices with the configured feature count")
        dtype = inputs.dtype
        x = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        projected, logdet, probe, inverse_length, scale, energy, active = self._radial(x[..., 0], direction)
        if self.features == 1:
            return projected[..., None].to(dtype), logdet
        companions, added_logdet = self._companions(x[..., 1:], probe, inverse_length, scale, energy, active, direction)
        mapped = torch.cat((projected[..., None], companions), dim=-1)
        return mapped.to(dtype), logdet + added_logdet

    def forward(self, x):
        return self._transform(x, 1)

    def inverse(self, y):
        return self._transform(y, -1)
