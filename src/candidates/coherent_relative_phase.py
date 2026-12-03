import math

import torch

from src.candidates.coherent_mean_detail import ROOT_HALF, _detail_geometry
from src.candidates.coherent_phase_anisotropic import _rotation_increment
from src.candidates.coherent_phase_hybrid import _hybrid_detail_change
from src.candidates.coherent_phase_ordered import CoherentOrderedPhaseWindowTransport
from src.candidates.large_motion import large_motion_transport
from src.candidates.monomial_fibre import _complex_product, _conjugate
from src.candidates.signed_polar_context import _soft_plane


def _relative_edge_change(left, right, center, direction, order):
    left_soft, left_rate = _soft_plane(left)
    right_soft, right_rate = _soft_plane(right)
    left_guard = left_rate[..., None] * left_soft
    coordinate = _complex_product(_conjugate(left_guard), right_soft)
    if order == 2:
        coordinate = _complex_product(coordinate, coordinate)
    offset = direction * _complex_product(center, coordinate)
    real, imaginary = offset.unbind(dim=-1)
    phase = (2 / order) * torch.atan2(imaginary, 1 + real)
    total_rate = left_rate + right_rate
    left_increment = _rotation_increment(left, phase * (left_rate / total_rate))
    right_increment = _rotation_increment(right, -phase * (right_rate / total_rate))
    squared = real.square() + imaginary.square()
    denominator_tail = real < -.5
    log_central = torch.log1p(torch.where(denominator_tail, 0, 2 * real + squared))
    log_tail = 2 * torch.hypot(1 + real, imaginary).log()
    logdet = torch.log1p(-squared) - torch.where(denominator_tail, log_tail, log_central)
    return left_increment, right_increment, logdet


def relative_detail_edge(left, right, center, direction, *, order=1):
    if left.shape != right.shape or left.shape[-1] != 2 or center.shape[-1] != 2:
        raise ValueError("use paired real planes and a two-coordinate circle center")
    if direction not in (1, -1) or order not in (1, 2):
        raise ValueError("use direction ±1 and relative harmonic order one or two")
    left_change, right_change, logdet = _relative_edge_change(left, right, center, direction, order)
    return left + left_change, right + right_change, logdet


class CoherentRelativePhaseWindowTransport(CoherentOrderedPhaseWindowTransport):
    def __init__(self, *, phase_mode="relative", edge_offsets=(0, 1), edge_order=1, relative_limit=1.6, **kwargs):
        super().__init__(**kwargs)
        edge_offsets = tuple(edge_offsets)
        if phase_mode not in ("marginal", "relative", "joint"):
            raise ValueError("use marginal, relative or joint phase motion")
        if not edge_offsets or len(edge_offsets) > 2 or len(set(edge_offsets)) != len(edge_offsets) or any(
                offset not in (0, 1) for offset in edge_offsets):
            raise ValueError("use one or both neighboring passes in the desired order")
        if edge_order not in (1, 2) or not 0 <= relative_limit < 2:
            raise ValueError("use relative harmonic order one or two and a center limit in [0,2)")
        self.phase_mode, self.edge_offsets, self.edge_order = phase_mode, edge_offsets, edge_order
        self.relative_limit = relative_limit

    def _edge_passes(self, detail, center, direction):
        total_change = torch.zeros_like(detail)
        logdet = detail.new_zeros(detail.shape[:-1])
        if not self.detail_angle or self.relative_limit == 0:
            return total_change, logdet
        offsets = self.edge_offsets if direction == 1 else self.edge_offsets[::-1]
        state = detail
        for offset in offsets:
            edge_count = (state.shape[-2] - offset) // 2
            if edge_count < 1:
                continue
            end = offset + 2 * edge_count
            left, right = state[..., offset:end, :].unflatten(-2, (edge_count, 2)).unbind(-2)
            center_left, center_right = center[..., offset:end, :].unflatten(-2, (edge_count, 2)).unbind(-2)
            edge_center = .5 * (center_left + center_right)
            edge_center = self.relative_limit * edge_center * (1 + edge_center.square().sum(dim=-1, keepdim=True)).rsqrt()
            left_change, right_change, step_logdet = _relative_edge_change(
                left, right, edge_center, direction, self.edge_order)
            edge_change = torch.stack((left_change, right_change), dim=-2).flatten(-3, -2)
            increment = torch.cat((torch.zeros_like(state[..., :offset, :]), edge_change,
                                   torch.zeros_like(state[..., end:, :])), dim=-2)
            state = state + increment
            total_change = total_change + increment
            edge_logdet = torch.stack((step_logdet, torch.zeros_like(step_logdet)), dim=-1).flatten(-2)
            logdet = logdet + torch.cat((torch.zeros_like(logdet[..., :offset]), edge_logdet,
                                        torch.zeros_like(logdet[..., end:])), dim=-1)
        return total_change, logdet

    def _pair_updates(self, z, w, direction):
        if self.phase_mode == "marginal" or not self.detail_angle:
            return super()._pair_updates(z, w, direction)
        mean = ROOT_HALF * z + ROOT_HALF * w
        detail_unit = math.sqrt(self.detail_scale)
        detail = (ROOT_HALF * z - ROOT_HALF * w) / detail_unit
        compact, inverse, softened = _detail_geometry(detail)
        energy, window, signature = self._mean_fields(mean, compact)
        parameters = self._parameters_at(signature).tanh()
        _, low, high, _ = self.energy_bounds
        half = .5 * (high - low)
        mean_shift, mean_logdet = large_motion_transport((energy - low) / half - 1, self.mean_limit * parameters[..., 0],
                                                        direction)
        mean_scale_change = (.5 * (half * mean_shift / energy.clamp_min(low)).log1p()).expm1()
        center = parameters[..., 2:4]
        marginal_center = self.angular_limit * center if self.phase_mode == "joint" else torch.zeros_like(center)
        contrast_code = parameters[..., 4] if self.independent_axes else parameters[..., 0]
        axis_code = parameters[..., 5] if self.independent_axes else 2 * signature[..., 0] * signature[..., 1]
        core_source = detail
        if direction == -1:
            edge_change, edge_logdet = self._edge_passes(detail, center, -1)
            core_source = detail + edge_change
            compact, inverse, softened = _detail_geometry(core_source)
        detail_change, detail_logdet, energy_change = _hybrid_detail_change(
            core_source, compact, inverse, softened, self.radial_limit * parameters[..., 1], marginal_center,
            self.anisotropy_limit * contrast_code, self.axis_limit * axis_code, direction, self.antipodal)
        if direction == 1:
            edge_change, edge_logdet = self._edge_passes(detail + detail_change, center, 1)
        output_inverse = inverse / (1 + energy_change * inverse)
        phase = self.phase_strength * window * energy_change * inverse * output_inverse
        mean_change = mean_scale_change[..., None] * mean + (1 + mean_scale_change)[..., None] * _rotation_increment(mean, phase)
        physical_detail_change = detail_unit * (detail_change + edge_change)
        return (z + ROOT_HALF * (mean_change + physical_detail_change),
                w + ROOT_HALF * (mean_change - physical_detail_change), mean_logdet + detail_logdet + edge_logdet)
