import math

import torch
from torch import nn
from torch.nn.functional import linear, scaled_dot_product_attention

from src.candidates.attention_kernel import two_harmonics
from src.candidates.unclipped_quadratic_inverse import unclipped_quadratic_displacement


def algebra_basis_product(dimension, left, right):
    if dimension == 1:
        return 0, 1
    half = dimension // 2
    if left < half and right < half:
        return algebra_basis_product(half, left, right)
    if left < half:
        index, sign = algebra_basis_product(half, right - half, left)
        return index + half, sign
    if right < half:
        index, sign = algebra_basis_product(half, left - half, right)
        return index + half, sign if right == 0 else -sign
    index, sign = algebra_basis_product(half, right - half, left - half)
    return index, -sign if right == half else sign


def algebra_left_table(dimension):
    if dimension not in (2, 4, 8):
        raise ValueError("the aligned frame supports width two, four or eight")
    index = torch.empty(dimension, dimension, dtype=torch.int64)
    signs = torch.empty(dimension, dimension)
    for left in range(dimension):
        for right in range(dimension):
            output, sign = algebra_basis_product(dimension, left, right)
            index[output, right] = left
            signs[output, right] = sign
    return index, signs


def smooth_step(t):
    t = t.clamp(0, 1)
    return t.square() * (3 - 2 * t)


def anchored_polar(anchor, unit, dimension, radial):
    inner, outer = radial
    peak = anchor.detach().abs().amax(dim=-1)
    observed = peak > math.exp(-outer)
    safe = torch.where(observed[..., None], anchor, unit.to(anchor))
    peak = torch.where(observed, peak, 1)
    scaled = safe / peak[..., None]
    norm = scaled.square().sum(dim=-1).sqrt()
    a = (peak / math.sqrt(dimension)).log() + norm.log()
    u = scaled / norm[..., None]
    visible = smooth_step((a + outer) / (outer - inner)) * observed
    guard = visible * smooth_step((outer - a) / (outer - inner))
    return a, u, visible, guard


def aligned_companion(partner, frame, dimension, support):
    inner, outer = support
    eligible = partner.detach().abs().amax(dim=-1) < math.sqrt(dimension) * outer
    small = torch.where(eligible[..., None], partner, 0)
    v = (frame.mT @ small[..., None]).squeeze(-1)
    tail = smooth_step((v.abs() - inner) / (outer - inner))
    return v, tail, eligible


class OrthogonalAnchorTransport(nn.Module):
    def __init__(self, features, bands=4, heads=2, width=6, bins=6, radial=(1.1, 2.2), companion=(2.5, 4.5),
                 max_deviation=0.8, positional=True, shift=0, companion_coordinates=None, compact_tables=False,
                 spline_builder=unclipped_quadratic_displacement):
        super().__init__()
        if not isinstance(bands, int) or bands < 1 or features % bands or heads < 1 or width < 1 or bins < 3:
            raise ValueError("use equal nonempty feature bands, positive head widths and at least three bins")
        dimension = features // bands
        indices, signs = algebra_left_table(dimension)
        if not all(0 < interval[0] < interval[1] < math.inf for interval in (radial, companion)):
            raise ValueError("specify two positive finite support and guard bounds for each chart type")
        if not 0 < max_deviation < 1 or not isinstance(shift, int):
            raise ValueError("require a strict slope budget and an integer pairing shift")
        if companion_coordinates is None:
            companion_coordinates = dimension
        if not isinstance(companion_coordinates, int) or not 1 <= companion_coordinates <= dimension:
            raise ValueError("choose one to all companion axes")
        self.features, self.bands, self.band_width = features, bands, dimension
        self.heads, self.width, self.bins = heads, width, bins
        self.radial, self.companion = tuple(radial), tuple(companion)
        self.positional, self.shift, self.max_deviation = positional, shift, max_deviation
        self.companion_coordinates = companion_coordinates
        self.spline_builder = spline_builder
        self.table_width = 1 + (companion_coordinates if compact_tables else dimension)
        self.table_channels = bins - 1
        signature_width = 2 * features + bands + (4 if positional else 0)
        self.projection = nn.Linear(signature_width, 3 * heads * width)
        self.readout = nn.Linear(heads * width, bands * self.table_width * (bins - 1), bias=False)
        self.base_table = nn.Parameter(torch.zeros(bands, self.table_width, bins - 1))
        nn.init.zeros_(self.readout.weight)
        self.register_buffer("left_index", indices.flatten(), persistent=False)
        self.register_buffer("left_sign", signs, persistent=False)
        self.register_buffer("unit", torch.eye(dimension)[0], persistent=False)
        self.register_buffer("active_axes", (torch.arange(self.table_width) <= companion_coordinates).float(), persistent=False)

    @staticmethod
    def _bounded_linear(inputs, projection):
        weight = projection.weight.to(inputs).tanh() / math.sqrt(projection.in_features)
        bias = projection.bias.to(inputs).tanh() if projection.bias is not None else None
        return linear(inputs, weight, bias)

    def _layout(self, state):
        if state.ndim < 2 or state.shape[-2] < 1 or state.shape[-1] != self.features:
            raise ValueError("expected a nonempty token axis and the configured number of features")
        shifted = state.roll(-self.shift, dims=-2) if self.shift and state.shape[-2] > 1 else state
        paired = shifted.shape[-2] - shifted.shape[-2] % 2
        packed = shifted[..., :paired, :].unflatten(-1, (self.bands, self.band_width))
        return shifted, packed.transpose(-3, -2).unflatten(-2, (paired // 2, 2))

    def _chart(self, pairs):
        first, second = pairs.unbind(-2)
        scale = math.sqrt(0.5)
        anchor, partner = scale * first + scale * second, scale * second - scale * first
        a, u, visible, ga = anchored_polar(anchor, self.unit, self.band_width, self.radial)
        frame = self._frame(u)
        v, tail, safe_partner = aligned_companion(partner, frame, self.band_width, self.companion)
        gate = ga * math.prod((1 - tail).unbind(dim=-1)) * safe_partner
        signature = torch.cat((visible[..., None] * u, gate[..., None] * tail * v.sign(), gate[..., None]), dim=-1)
        coordinates = torch.cat((a[..., None] / self.radial[0], v / self.companion[0]), dim=-1)
        return anchor, frame, coordinates, gate, signature

    def _frame(self, u):
        axes = self.band_width, self.band_width
        return u.index_select(-1, self.left_index).unflatten(-1, axes) * self.left_sign.to(u)

    def _tables(self, signature):
        signature = signature.transpose(-3, -2).flatten(-2)
        if self.positional:
            signature = torch.cat((signature, two_harmonics(signature)), dim=-1)
        projected = self._bounded_linear(signature, self.projection).tanh().unflatten(-1, (3, self.heads, self.width))
        query, key, value = (part.transpose(-3, -2) for part in projected.unbind(-3))
        context = scaled_dot_product_attention(query, key, value).transpose(-3, -2).flatten(-2)
        offsets = self._bounded_linear(context, self.readout).unflatten(-1, (self.bands, self.table_width, self.table_channels))
        return offsets.transpose(-4, -3) + self.base_table.to(offsets).unsqueeze(-3)

    def _transform(self, inputs, direction):
        dtype = inputs.dtype
        state = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        shifted, pairs = self._layout(state)
        if pairs.shape[-3] == 0:
            return inputs, state.new_zeros(inputs.shape[:-2])
        anchor, frame, coordinates, gate, signature = self._chart(pairs)
        tables = self._tables(signature)
        masked = gate[..., None, None] * self.active_axes.to(gate)[..., None]
        change, point_logdet = self.spline_builder(coordinates[..., :self.table_width], tables, masked, 1.0,
                                                  self.max_deviation, direction)
        log_radius_change = self.radial[0] * change[..., 0, 0]
        anchor_delta = log_radius_change.expm1()[..., None] * anchor
        coords_delta = self.companion[0] * change[..., 1:, 0]
        partner_delta = (frame[..., :self.table_width - 1] @ coords_delta[..., None]).squeeze(-1)
        first_delta = (anchor_delta - partner_delta) * math.sqrt(0.5)
        second_delta = (anchor_delta + partner_delta) * math.sqrt(0.5)
        moved = pairs + torch.stack((first_delta, second_delta), dim=-2)
        moved = moved.flatten(-3, -2).transpose(-3, -2).flatten(-2)
        if shifted.shape[-2] != moved.shape[-2]:
            moved = torch.cat((moved, shifted[..., -1:, :]), dim=-2)
        if self.shift:
            moved = moved.roll(self.shift, dims=-2)
        logdet = self.band_width * log_radius_change + point_logdet[..., 0].sum(dim=-1)
        return moved.to(dtype), logdet.sum(dim=(-1, -2))

    def forward(self, inputs):
        return self._transform(inputs, 1)

    def inverse(self, outputs):
        return self._transform(outputs, -1)
