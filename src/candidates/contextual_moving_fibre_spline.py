import math

import torch
from torch import nn
from torch.nn.functional import linear

from src.architectures.spline_transport import rational_quadratic_spline, spline_derivatives, spline_knots
from src.candidates.moving_fibre_spline import MovingFibreSpline


class ContextualMovingFibreSpline(MovingFibreSpline):
    def __init__(self, features, bins=8, bound=3.0, width=8, positional=True, mean_query=False, heads=2,
                 initial_a=1.0, log_bound=0.9, source_energy=False):
        super().__init__(features, bins, bound, initial_a, log_bound)
        if width < 1 or heads < 1:
            raise ValueError("attention width and head count must be positive")
        self.bins = bins
        self.width = width
        self.heads = heads
        self.positional = positional
        self.mean_query = mean_query
        self.source_energy = source_energy
        if features > 1:
            signature_width = features + (4 if positional else 0)
            self.query = nn.Linear(signature_width, heads * width)
            self.key = nn.Linear(signature_width, heads * width)
            self.value = nn.Linear(signature_width, heads * width)
            self.readout = nn.Linear(heads * width, 3 * bins - 1, bias=False)
            nn.init.zeros_(self.readout.weight)

    @staticmethod
    def _bounded_linear(inputs, projection):
        weights = projection.weight.to(inputs).tanh() / math.sqrt(projection.in_features)
        bias = projection.bias.to(inputs).tanh() if projection.bias is not None else None
        return linear(inputs, weights, bias)

    def _signature(self, unit, damped_residual):
        signature = torch.cat((unit[..., None], damped_residual), dim=-1)
        if self.positional:
            indices = torch.arange(unit.shape[-1], dtype=unit.dtype, device=unit.device)
            phase = indices[..., None] * unit.new_tensor([1.0, 0.07])
            position = torch.cat((phase.sin(), phase.cos()), dim=-1).expand(*unit.shape, 4)
            signature = torch.cat((signature, position), dim=-1)
        return signature

    def _queries_keys_values(self, signature):
        shape = (*signature.shape[:-1], self.heads, self.width)
        query = self._bounded_linear(signature, self.query).tanh().reshape(shape).transpose(-3, -2)
        key = self._bounded_linear(signature, self.key).tanh().reshape(shape).transpose(-3, -2)
        value = self._bounded_linear(signature, self.value).tanh().reshape(shape).transpose(-3, -2)
        return 1 + 0.5 * query, 1 + 0.5 * key, value

    def _context(self, query, key, value, weights, source_weights=None):
        if source_weights is None:
            moment = (key.mT @ value) / key.shape[-2]
            key_mass = key.mean(dim=-2)[..., None]
        else:
            source_weights = source_weights[..., None, :, None]
            weighted_key = key * source_weights
            moment = weighted_key.mT @ value
            key_mass = weighted_key.sum(dim=-2)[..., None]
        if self.mean_query:
            if source_weights is None:
                query = query.mean(dim=-2, keepdim=True)
            else:
                mass = source_weights.sum(dim=-2, keepdim=True)
                query = (query * source_weights).sum(dim=-2, keepdim=True) / torch.where(mass > 0, mass, 1)
        denominator = query @ key_mass
        attended = (query @ moment) / torch.where(denominator > 0, denominator, 1)
        if self.mean_query:
            attended = attended.expand_as(key)
        mass = weights.sum(dim=-2)[..., None, :, None]
        pooled = (weights.mT[..., None, :, :] @ attended) / torch.where(mass > 0, mass, 1)
        return pooled.transpose(-3, -2).flatten(-2)

    def _companions(self, x, probe, inverse_length, probe_scale, radius_square, has_probe, direction):
        unit = probe * inverse_length
        column_scale = self._binary_scale(x.detach().abs().amax(dim=-2).clamp_min(1))
        reduced = x / column_scale[..., None, :]
        coefficient = (probe[..., :, None] * reduced).sum(dim=-2) * inverse_length
        inverse_column_scale = column_scale.reciprocal()
        scaled_bound = self.bound * inverse_column_scale
        active = has_probe & (coefficient.abs() <= scaled_bound)
        values = torch.where(active, coefficient, 0) * column_scale
        residual = reduced - unit[..., :, None] * coefficient[..., None, :]
        residual_square = residual.square().sum(dim=-2)
        tail_square = (coefficient.abs() - scaled_bound).clamp_min(0).square()
        context_square = inverse_column_scale.square() + residual_square + tail_square
        safe_context_square = torch.where(context_square > 0, context_square, 1)
        damped_residual = residual * safe_context_square.rsqrt()[..., None, :]
        weights = unit[..., None].square() + damped_residual.square()
        source_weights = unit.square() + damped_residual.square().sum(dim=-1) if self.source_energy else None
        query, key, value = self._queries_keys_values(self._signature(unit, damped_residual))
        context = self._context(query, key, value, weights, source_weights)
        offsets = self._bounded_linear(context, self.readout)
        widths, heights, derivatives = offsets.split((self.bins, self.bins, self.bins - 1), dim=-1)
        common_scale = torch.maximum(probe_scale, column_scale)
        scaled_radius_square = (probe_scale / common_scale).square() * radius_square
        scaled_residual_square = (column_scale / common_scale).square() * residual_square
        denominator = common_scale.reciprocal().square() + scaled_radius_square + scaled_residual_square
        gate = torch.where(active, scaled_radius_square / torch.where(active, denominator, 1), 0)[..., None]
        x_knots = spline_knots(self.log_widths.to(x) + widths, self.bound, gate=gate)
        y_knots = spline_knots(self.log_heights.to(x) + heights, self.bound, gate=gate)
        slopes = spline_derivatives(self.log_derivatives.to(x) + derivatives, gate=gate)
        change, logdet = rational_quadratic_spline(
            values[..., None], x_knots, y_knots, slopes, self.bound, direction, displacement=True
        )
        displacement = torch.where(active, change[..., 0], 0)
        logdet = torch.where(active, logdet[..., 0], 0).sum(dim=-1)
        return x + unit[..., :, None] * displacement[..., None, :], logdet
