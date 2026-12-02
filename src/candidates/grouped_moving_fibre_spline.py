import torch
from torch.nn.functional import pad

from src.architectures.spline_transport import rational_quadratic_spline, spline_derivatives, spline_knots
from src.candidates.contextual_moving_fibre_spline import ContextualMovingFibreSpline


class GroupedMovingFibreSpline(ContextualMovingFibreSpline):
    def __init__(self, features, group_size=4, bins=8, bound=3.0, width=8, positional=True, mean_query=False,
                 heads=2, initial_a=1.0, log_bound=0.9, knot_builder=spline_knots):
        super().__init__(features, bins, bound, width, positional, mean_query, heads, initial_a, log_bound)
        if group_size < 1:
            raise ValueError("group size must be positive")
        self.group_size = group_size
        self.knot_builder = knot_builder

    def _group_context(self, unit, damped_residual, angular_gate, tokens):
        groups, group_size = unit.shape[-2:]
        x = (unit * angular_gate).flatten(-2)[..., :tokens]
        y = (damped_residual * angular_gate[..., None]).flatten(-3, -2)[..., :tokens, :]
        query, key, value = self._queries_keys_values(self._signature(x, y))
        moment = (key.mT @ value) / tokens
        key_mass = key.mean(dim=-2)[..., None]
        if self.mean_query:
            query = query.mean(dim=-2, keepdim=True)
        attended = (query @ moment) / (query @ key_mass)
        if self.mean_query:
            attended = attended.expand_as(key)
        padding = groups * group_size - tokens
        if padding:
            attended = pad(attended, (0, 0, 0, padding))
        attended = attended.reshape(*attended.shape[:-2], groups, group_size, self.width).transpose(-4, -3)
        weights = unit[..., None].square() + damped_residual.square()
        mass = weights.sum(dim=-2)[..., None, :, None]
        pooled = (weights.mT[..., None, :, :] @ attended) / torch.where(mass > 0, mass, 1)
        return pooled.transpose(-3, -2).flatten(-2)

    def _spline_displacement(self, values, offsets, gate, direction):
        knots, derivatives = offsets.split((2 * self.bins, self.bins - 1), dim=-1)
        knot_offsets = knots.unflatten(-1, (2, self.bins)).movedim(-2, 0)
        base_knots = torch.stack((self.log_widths, self.log_heights)).to(values)
        base_knots = base_knots.reshape(2, *([1] * (values.ndim - 1)), self.features - 1, self.bins)
        x_knots, y_knots = self.knot_builder(base_knots + knot_offsets, self.bound, gate=gate).unbind(0)
        slopes = spline_derivatives(self.log_derivatives.to(values) + derivatives, gate=gate)
        return rational_quadratic_spline(
            values[..., None], x_knots, y_knots, slopes, self.bound, direction, displacement=True
        )

    def _transform(self, inputs, direction):
        if inputs.ndim < 2 or inputs.shape[-2] < 1 or inputs.shape[-1] != self.features:
            raise ValueError("expected nonempty token matrices with the configured feature count")
        dtype = inputs.dtype
        x = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        tokens = x.shape[-2]
        group_size = min(self.group_size, tokens)
        groups = (tokens + group_size - 1) // group_size
        padding = groups * group_size - tokens
        padded = pad(x, (0, 0, 0, padding)) if padding else x
        grouped = padded.reshape(*x.shape[:-2], groups, group_size, self.features)
        projected, logdet, probe, inverse_length, scale, energy, has_probe = self._radial(grouped[..., 0], direction)
        logdet = logdet.sum(dim=-1)
        if padding or self.features > 1:
            angular_gate = energy / (scale.reciprocal().square() + energy)
        if padding:
            gain = (self.log_bound * self.shape.to(x).tanh()).expm1()
            logdet = logdet - 0.5 * direction * padding * torch.log1p(gain * angular_gate[..., -1, 0])
        if self.features == 1:
            return projected.flatten(-2)[..., :tokens, None].to(dtype), logdet
        unit = probe * inverse_length
        companions = grouped[..., 1:]
        column_min, column_max = torch.aminmax(companions.detach(), dim=-2)
        column_peak = torch.maximum(-column_min, column_max)
        _, exponent = torch.frexp(column_peak)
        column_scale = torch.ldexp(torch.ones_like(column_peak), exponent.clamp_min(1) - 1)
        reduced = companions / column_scale[..., None, :]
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
        context = self._group_context(unit, damped_residual, angular_gate, tokens)
        offsets = self._bounded_linear(context, self.readout)
        common_scale = torch.maximum(scale, column_scale)
        scaled_radius_square = (scale / common_scale).square() * energy
        scaled_residual_square = (column_scale / common_scale).square() * residual_square
        denominator = common_scale.reciprocal().square() + scaled_radius_square + scaled_residual_square
        gate = torch.where(active, scaled_radius_square / torch.where(active, denominator, 1), 0)[..., None]
        change, point_logdet = self._spline_displacement(values, offsets, gate, direction)
        displacement = change[..., 0]
        point_logdet = point_logdet[..., 0].sum(dim=(-2, -1))
        mapped = torch.cat((projected[..., None], companions + unit[..., :, None] * displacement[..., None, :]), dim=-1)
        return mapped.flatten(-3, -2)[..., :tokens, :].to(dtype), logdet + point_logdet
