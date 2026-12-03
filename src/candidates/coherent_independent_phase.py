import math

import torch
from torch import nn

from src.candidates.attention_kernel import two_harmonics
from src.candidates.coherent_mean_detail import ROOT_HALF, _angle_increment, _detail_geometry
from src.candidates.coherent_phase_anisotropic import _rotation_increment
from src.candidates.coherent_phase_hybrid import _even_angle_change, _hybrid_detail_change
from src.candidates.coherent_phase_ordered import CoherentOrderedPhaseWindowTransport, ordered_remote_attention
from src.candidates.coherent_relative_phase import _relative_edge_change
from src.candidates.large_motion import large_motion_transport
from src.candidates.monomial_fibre import _complex_product, _conjugate
from src.candidates.signed_polar_context import _soft_plane


def _symmetric_edge_change(left, right, center, direction, order):
    left_soft, left_rate = _soft_plane(left)
    right_soft, right_rate = _soft_plane(right)
    total_rate = left_rate + right_rate
    coordinate = (.5 * total_rate)[..., None] * _complex_product(_conjugate(left_soft), right_soft)
    if order == 2:
        coordinate = _complex_product(coordinate, coordinate)
    offset = direction * _complex_product(center, coordinate)
    real, imaginary = offset.unbind(dim=-1)
    phase = (2 / order) * torch.atan2(imaginary, 1 + real)
    left_increment = _rotation_increment(left, phase * (left_rate / total_rate))
    right_increment = _rotation_increment(right, -phase * (right_rate / total_rate))
    squared = real.square() + imaginary.square()
    return left_increment, right_increment, torch.log1p(-squared) - torch.log1p(2 * real + squared)


class CoherentIndependentPhaseWindowTransport(CoherentOrderedPhaseWindowTransport):
    def __init__(self, *, branch="relative", width=19, addon_context_width=9, independent_axes=True,
                 addon_limit=1.6, addon_order=None, edge_offsets=(0, 1), edge_guard="original", **kwargs):
        super().__init__(width=width, independent_axes=independent_axes, **kwargs)
        edge_offsets = tuple(edge_offsets)
        if branch not in ("relative", "marginal", "none") or edge_guard not in ("original", "symmetric"):
            raise ValueError("use a supported independent phase branch and relative edge guard")
        if not isinstance(addon_context_width, int) or not 1 <= addon_context_width <= width:
            raise ValueError("the add-on context width must be positive and no larger than the head width")
        if not 0 <= addon_limit < 2 or addon_order not in (None, 1, 2):
            raise ValueError("use an add-on center limit in [0,2) and harmonic order one or two")
        if not edge_offsets or len(edge_offsets) > 2 or len(set(edge_offsets)) != len(edge_offsets) or any(
                offset not in (0, 1) for offset in edge_offsets):
            raise ValueError("use one or both nearest matching offsets in the desired order")
        self.branch, self.edge_offsets, self.edge_guard = branch, edge_offsets, edge_guard
        self.addon_context_width, self.addon_limit, self.addon_order = addon_context_width, addon_limit, addon_order
        self.addon_local = nn.Linear(7, 2)
        self.addon_remote = nn.Linear(self.heads * addon_context_width, 2, bias=False)
        nn.init.zeros_(self.addon_local.weight)
        nn.init.zeros_(self.addon_local.bias)
        nn.init.zeros_(self.addon_remote.weight)

    def _readouts(self, signature):
        magnitude_sq = signature.square().sum(dim=-1, keepdim=True)
        routing = torch.cat((magnitude_sq, two_harmonics(signature)), dim=-1)
        local = torch.cat((signature, routing), dim=-1)
        values = signature if self.value_kind != "axis" else _complex_product(signature, signature)
        query_key = self._project(routing, self.query_key).tanh().unflatten(-1, (2, self.heads, self.width))
        query, key = (part.transpose(-3, -2) for part in query_key.unbind(-3))
        value = self._project(torch.cat((values, routing), dim=-1), self.value).tanh()
        value = value.unflatten(-1, (self.heads, self.width)).transpose(-3, -2)
        context = ordered_remote_attention(query, key, value, order=self.order, neighbor_weight=self.neighbor_weight)
        if self.value_kind == "local":
            context = context * 0
        addon_context = context[..., :self.addon_context_width].transpose(-3, -2).flatten(-2)
        native_context = context.transpose(-3, -2).flatten(-2)
        base = self._project(local, self.local) + 2 * self._project(native_context, self.remote)
        addon = self._project(local, self.addon_local) + 2 * self._project(addon_context, self.addon_remote)
        return base.tanh(), addon.tanh()

    def _center(self, values):
        return self.addon_limit * values * (1 + values.square().sum(dim=-1, keepdim=True)).rsqrt()

    def _addon_changes(self, detail, code, direction):
        order = self.addon_order
        if self.branch == "marginal":
            center = self._center(code)
            if order == 1:
                return _angle_increment(detail, center, _detail_geometry(detail)[2], direction)
            return _even_angle_change(detail, center, direction)
        order = order if order is not None else 1
        action = _relative_edge_change if self.edge_guard == "original" else _symmetric_edge_change
        total_change = torch.zeros_like(detail)
        logdet = detail.new_zeros(detail.shape[:-1])
        state = detail
        offsets = self.edge_offsets if direction == 1 else self.edge_offsets[::-1]
        for offset in offsets:
            count = (state.shape[-2] - offset) // 2
            if count < 1:
                continue
            end = offset + 2 * count
            left, right = state[..., offset:end, :].unflatten(-2, (count, 2)).unbind(-2)
            paired_code = code[..., offset:end, :].unflatten(-2, (count, 2))
            center = self._center(paired_code.mean(dim=-2))
            left_change, right_change, edge_logdet = action(left, right, center, direction, order)
            edge_change = torch.stack((left_change, right_change), dim=-2).flatten(-3, -2)
            increment = torch.cat((torch.zeros_like(state[..., :offset, :]), edge_change,
                                   torch.zeros_like(state[..., end:, :])), dim=-2)
            state = state + increment
            total_change = total_change + increment
            contribution = torch.stack((edge_logdet, torch.zeros_like(edge_logdet)), dim=-1).flatten(-2)
            logdet = logdet + torch.cat((torch.zeros_like(logdet[..., :offset]), contribution,
                                        torch.zeros_like(logdet[..., end:])), dim=-1)
        return total_change, logdet

    def _pair_updates(self, z, w, direction):
        if self.branch == "none" or self.addon_limit == 0:
            return super()._pair_updates(z, w, direction)
        mean = ROOT_HALF * z + ROOT_HALF * w
        detail_unit = math.sqrt(self.detail_scale)
        detail = (ROOT_HALF * z - ROOT_HALF * w) / detail_unit
        compact, inverse, softened = _detail_geometry(detail)
        energy, window, signature = self._mean_fields(mean, compact)
        parameters, code = self._readouts(signature)
        _, low, high, _ = self.energy_bounds
        half = .5 * (high - low)
        mean_shift, mean_logdet = large_motion_transport((energy - low) / half - 1, self.mean_limit * parameters[..., 0],
                                                        direction)
        mean_scale_change = (.5 * (half * mean_shift / energy.clamp_min(low)).log1p()).expm1()
        center = self.angular_limit * parameters[..., 2:4] if self.detail_angle else torch.zeros_like(parameters[..., 2:4])
        contrast_code = parameters[..., 4] if self.independent_axes else parameters[..., 0]
        axis_code = parameters[..., 5] if self.independent_axes else 2 * signature[..., 0] * signature[..., 1]
        core_source = detail
        if direction == -1:
            addon_change, addon_logdet = self._addon_changes(detail, code, -1)
            core_source = detail + addon_change
            compact, inverse, softened = _detail_geometry(core_source)
        detail_change, detail_logdet, energy_change = _hybrid_detail_change(
            core_source, compact, inverse, softened, self.radial_limit * parameters[..., 1], center,
            self.anisotropy_limit * contrast_code, self.axis_limit * axis_code, direction, self.antipodal)
        if direction == 1:
            addon_change, addon_logdet = self._addon_changes(detail + detail_change, code, 1)
        output_inverse = inverse / (1 + energy_change * inverse)
        phase = self.phase_strength * window * energy_change * inverse * output_inverse
        mean_change = mean_scale_change[..., None] * mean + (1 + mean_scale_change)[..., None] * _rotation_increment(mean, phase)
        physical_detail_change = detail_unit * (detail_change + addon_change)
        return (z + ROOT_HALF * (mean_change + physical_detail_change),
                w + ROOT_HALF * (mean_change - physical_detail_change), mean_logdet + detail_logdet + addon_logdet)
