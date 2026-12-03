import math

import torch

from src.candidates.coherent_mean_detail import ROOT_HALF, _detail_geometry
from src.candidates.coherent_phase_window import CoherentPhaseWindowTransport, _perpendicular
from src.candidates.large_motion import large_motion_transport
from src.candidates.signed_polar_context import _soft_plane


def _rotation_increment(values, phase):
    cosine_change = -2 * (.5 * phase).sin().square()
    return cosine_change[..., None] * values + phase.sin()[..., None] * _perpendicular(values)


def _axis_increment(values, angle):
    _, damping = _soft_plane(values)
    return _rotation_increment(values, angle * damping)


def _anisotropic_detail_change(values, strengths, angle, direction):
    aligned = values + _axis_increment(values, angle)
    root = torch.hypot(aligned, torch.full_like(aligned, math.sqrt(2)))
    fraction = (aligned / root).square()
    reciprocal = (math.sqrt(2) / root).square()
    if direction == -1:
        coefficient = 1 + strengths * reciprocal
        discriminant = coefficient.square() - 4 * strengths * reciprocal * fraction
        fraction = 2 * fraction / (coefficient + discriminant.sqrt())
        reciprocal = reciprocal / (1 - strengths * fraction * reciprocal)
    forward_scale = (strengths * reciprocal).log1p()
    component_change = aligned * (.5 * direction * forward_scale).expm1()
    moved = aligned + component_change
    change = component_change + (_axis_increment(moved, -angle) - _axis_increment(aligned, -angle))
    point_ld = (strengths * reciprocal.square()).log1p() - .5 * forward_scale
    return change, direction * point_ld.sum(dim=-1), direction * (strengths * fraction).sum(dim=-1)


def anisotropic_detail_transport(values, strengths, angle, direction):
    if values.shape[-1] != 2 or strengths.shape[-1] != 2 or direction not in (1, -1):
        raise ValueError("use real planes with two component strengths and direction ±1")
    change, logdet, _ = _anisotropic_detail_change(values, strengths, angle, direction)
    return values + change, logdet


class CoherentAnisotropicPhaseWindowTransport(CoherentPhaseWindowTransport):
    def __init__(self, *, axis_limit=math.pi / 2, **kwargs):
        super().__init__(**kwargs)
        if not 0 <= axis_limit < math.inf:
            raise ValueError("use a nonnegative finite axis angle limit")
        self.axis_limit = axis_limit

    def _pair_updates(self, z, w, direction):
        mean = ROOT_HALF * z + ROOT_HALF * w
        detail_unit = math.sqrt(self.detail_scale)
        detail = (ROOT_HALF * z - ROOT_HALF * w) / detail_unit
        compact, inverse, _ = _detail_geometry(detail)
        energy, window, signature = self._mean_fields(mean, compact)
        parameters = self._parameters_at(signature).tanh()
        _, low, high, _ = self.energy_bounds
        half = .5 * (high - low)
        mean_shift, mean_logdet = large_motion_transport((energy - low) / half - 1, self.mean_limit * parameters[..., 0],
                                                        direction)
        mean_scale_change = (.5 * (half * mean_shift / energy.clamp_min(low)).log1p()).expm1()
        angle = self.axis_limit * parameters[..., 3]
        if not self.detail_angle:
            angle = angle * 0
        detail_change, detail_logdet, energy_change = _anisotropic_detail_change(
            detail, self.radial_limit * parameters[..., 1:3], angle, direction)
        output_inverse = inverse / (1 + energy_change * inverse)
        phase = self.phase_strength * window * energy_change * inverse * output_inverse
        mean_change = mean_scale_change[..., None] * mean + (1 + mean_scale_change)[..., None] * _rotation_increment(mean, phase)
        detail_change = detail_unit * detail_change
        return (z + ROOT_HALF * (mean_change + detail_change), w + ROOT_HALF * (mean_change - detail_change),
                mean_logdet + detail_logdet)
