import math

import torch
from torch import nn
from torch.nn.functional import linear

from src.candidates.attention_kernel import bounded_attention, two_harmonics
from src.candidates.grouped_quadratic_fibre import quadratic_spline_displacement


class PairPolarTransport(nn.Module):
    def __init__(self, features, heads=2, width=8, bins=4, inner=(0.65, 0.65, 0.60), outer=(1.50, 1.50, 1.50),
                 max_deviation=0.8, positional=False, mean_query=False, shift=0, initial_amount=0.0,
                 spline_builder=quadratic_spline_displacement):
        super().__init__()
        if features < 2 or heads < 1 or width < 1 or bins < 3 or not 0 < max_deviation < 1:
            raise ValueError("pair polar transport needs two features, positive attention widths, three bins and a slope budget in (0, 1)")
        if len(inner) != 3 or len(outer) != 3 or not all(0 < a < b and math.isfinite(b) for a, b in zip(inner, outer)):
            raise ValueError("inner and outer bounds must each have three finite coordinates with 0 < inner < outer")
        if max(outer[:2]) > 8 or outer[2] > 4:
            raise ValueError("float32 polar guards require outer log norms at most 8 and outer correlation coordinate at most 4")
        if not isinstance(shift, int):
            raise ValueError("pairing shift must be an integer")
        self.features = features
        self.heads = heads
        self.width = width
        self.bins = bins
        self.max_deviation = max_deviation
        self.positional = positional
        self.mean_query = mean_query
        self.shift = shift
        self.spline_builder = spline_builder
        self.register_buffer("inner", torch.tensor(inner, dtype=torch.float64), persistent=False)
        self.register_buffer("outer", torch.tensor(outer, dtype=torch.float64), persistent=False)
        self.register_buffer("regular_frame", torch.eye(2, features), persistent=False)
        self.projection = nn.Linear(2 * features + 1 + (4 if positional else 0), 3 * heads * width)
        self.readout = nn.Linear(heads * width, 3 * (bins - 1), bias=False)
        self.base_table = nn.Parameter(self._initial_table(initial_amount))
        nn.init.zeros_(self.readout.weight)

    def _initial_table(self, initial_amount):
        if isinstance(initial_amount, (float, int)):
            initial_amount = (initial_amount,) * 3
        if len(initial_amount) != 3 or not all(abs(amount) < self.max_deviation / 4 for amount in initial_amount):
            raise ValueError("initial normalized bump amplitudes must lie strictly inside the slope budget divided by four")
        knots = [(2 * i - self.bins) / self.bins for i in range(1, self.bins)]
        slopes = [-4 * x if abs(x) <= 0.5 else -4 * math.copysign(1 - abs(x), x) for x in knots]
        return torch.tensor([[math.atanh(2 * amount * slope / self.max_deviation) for slope in slopes]
                             for amount in initial_amount])

    def _pair_layout(self, x):
        if x.ndim < 2 or x.shape[-2] < 1 or x.shape[-1] != self.features:
            raise ValueError("expected a nonempty token axis and the configured number of features")
        shifted = x.roll(-self.shift, dims=-2) if self.shift and x.shape[-2] > 1 else x
        paired = shifted.shape[-2] - shifted.shape[-2] % 2
        return shifted, shifted[..., :paired, :].unflatten(-2, (paired // 2, 2))

    def _coordinates(self, pairs):
        inner, outer = self.inner.to(pairs), self.outer.to(pairs)
        peak = pairs.detach().abs().amax(dim=-1)
        lower = (-outer[:2]).exp() / math.sqrt(self.features)
        observed = ((peak > lower) & (peak < outer[:2].exp())).all(dim=-1)
        safe = torch.where(observed[..., None, None], pairs, self.regular_frame.to(pairs))
        lengths = safe.square().sum(dim=-1).sqrt()
        log_lengths = lengths.log()
        unit = safe / lengths[..., None]
        correlation = (unit[..., 0, :] * unit[..., 1, :]).sum(dim=-1)
        regular = observed & (log_lengths.abs() < outer[:2]).all(dim=-1) & (correlation.abs() < outer[2].tanh())
        safe_correlation = torch.where(regular, correlation, 0)
        coordinates = torch.cat((log_lengths, safe_correlation.atanh()[..., None]), dim=-1)
        coordinates = torch.where(regular[..., None], coordinates, 0)
        ramp = ((outer - coordinates.abs()) / (outer - inner)).clamp(0, 1)
        guard_a, guard_b, guard_c = (ramp.square() * (3 - 2 * ramp)).unbind(-1)
        guard = guard_a * guard_b * guard_c * regular
        return coordinates, guard, regular, inner

    @staticmethod
    def _gram_root(coordinates):
        a, b, c = coordinates.unbind(-1)
        la, lb = a.exp(), b.exp()
        cross = la * lb
        determinant_root = cross / c.cosh()
        diagonal_a, diagonal_b = la.square(), lb.square()
        correlation = cross * c.tanh()
        scale = (diagonal_a + diagonal_b + 2 * determinant_root).rsqrt()
        root = torch.stack((diagonal_a + determinant_root, correlation, correlation, diagonal_b + determinant_root), dim=-1)
        return (root * scale[..., None]).unflatten(-1, (2, 2)), determinant_root

    @staticmethod
    def _bounded_linear(inputs, projection):
        matrix = projection.weight.to(inputs).tanh() / math.sqrt(projection.in_features)
        bias = projection.bias.to(inputs).tanh() if projection.bias is not None else None
        return linear(inputs, matrix, bias)

    def _tables(self, frame, guard):
        signature = torch.cat((guard[..., None] * frame.flatten(-2), guard[..., None]), dim=-1)
        if self.positional:
            signature = torch.cat((signature, two_harmonics(signature)), dim=-1)
        projected = self._bounded_linear(signature, self.projection).tanh().unflatten(-1, (3, self.heads, self.width))
        query, key, value = (part.transpose(-3, -2) for part in projected.unbind(-3))
        if self.mean_query:
            query = query.mean(dim=-2, keepdim=True).expand_as(query)
        context = bounded_attention(query, key, value, "linear").transpose(-3, -2).flatten(-2)
        offsets = self._bounded_linear(context, self.readout).unflatten(-1, (3, self.bins - 1))
        return self.base_table.to(offsets) + offsets

    def pair_guards(self, x):
        state = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        _, pairs = self._pair_layout(state)
        if pairs.shape[-3] == 0:
            shape = (*x.shape[:-2], 0)
            return state.new_empty(shape), state.new_empty((*shape, 3), dtype=torch.bool)
        coordinates, guard, regular, inner = self._coordinates(pairs)
        return guard, regular[..., None] & (coordinates.abs() < inner)

    def _transform(self, inputs, direction):
        dtype = inputs.dtype
        x = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        shifted, pairs = self._pair_layout(x)
        if pairs.shape[-3] == 0:
            return inputs, x.new_zeros(x.shape[:-2])
        coordinates, guard, regular, inner = self._coordinates(pairs)
        root, determinant_root = self._gram_root(coordinates)
        inverse_entries = torch.stack((root[..., 1, 1], -root[..., 0, 1], -root[..., 1, 0], root[..., 0, 0]), dim=-1)
        inverse_root = (inverse_entries / determinant_root[..., None]).unflatten(-1, (2, 2))
        regular_pairs = torch.where(regular[..., None, None], pairs, 0)
        frame = inverse_root @ regular_pairs
        tables = self._tables(frame, guard)
        displacement, point_logdet = self.spline_builder(
            coordinates / inner, tables, guard[..., None, None], 1.0, self.max_deviation, direction
        )
        movement = inner * displacement[..., 0]
        new_root, _ = self._gram_root(coordinates + movement)
        mapped = (pairs + (new_root - root) @ frame).flatten(-3, -2)
        if shifted.shape[-2] != mapped.shape[-2]:
            mapped = torch.cat((mapped, shifted[..., -1:, :]), dim=-2)
        if self.shift:
            mapped = mapped.roll(self.shift, dims=-2)
        correlation_move = movement[..., 2]
        log_cosh_ratio = torch.log1p(2 * (0.5 * correlation_move).sinh().square()
                                   + coordinates[..., 2].tanh() * correlation_move.sinh())
        chart_logdet = self.features * movement[..., :2].sum(dim=-1) - (self.features - 1) * log_cosh_ratio
        return mapped.to(dtype), (point_logdet[..., 0].sum(dim=-1) + chart_logdet).sum(dim=-1)

    def forward(self, x):
        return self._transform(x, 1)

    def inverse(self, y):
        return self._transform(y, -1)
