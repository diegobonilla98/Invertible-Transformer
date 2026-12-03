import math

import torch

from src.candidates.ball_companion_transport import BallCompanionTransport
from src.candidates.overlap_cycle_phase import _complex_conjugate, _complex_product


SOFTENER = 0.04
GAIN_CAP = 0.55
PROFILE_PEAK_POSITION = 2 * SOFTENER / (3 * SOFTENER + math.sqrt(9 * SOFTENER**2 + 8 * SOFTENER))
PROFILE_PEAK = PROFILE_PEAK_POSITION / (PROFILE_PEAK_POSITION + SOFTENER) * (1 - PROFILE_PEAK_POSITION)**2


def guarded_companion_planes(values):
    eligible = (values.detach().abs() <= 1).all(dim=-1, keepdim=True)
    safe = torch.where(eligible, values, 0).unflatten(-1, (2, 2))
    squared_radius = safe.square().sum(dim=-1)
    profile = (1 - squared_radius).clamp_min(0).square()
    profile = profile * (squared_radius / (squared_radius + SOFTENER)) / PROFILE_PEAK
    pair_profile = profile[..., 0] * profile[..., 1]
    return safe, squared_radius, pair_profile


def rotation_displacement(planes, directions):
    cosine, sine = directions.unbind(dim=-1)
    real, imaginary = planes.unbind(dim=-1)
    cosine_change = -sine.square() / (1 + cosine)
    displacement = torch.stack((cosine_change * real - sine * imaginary,
                                sine * real + cosine_change * imaginary), dim=-1)
    return displacement.flatten(-2)


def companion_character_displacement(values, parameters, gate, direction, geometry="mixed", order=1):
    if geometry not in ("mixed", "independent") or order not in (1, 2):
        raise ValueError("use mixed or independent characters of order one or two")
    planes, squared_radius, profile = guarded_companion_planes(values)
    norm = torch.where(squared_radius > 0, squared_radius, 1).sqrt()
    unit = planes / norm[..., None]
    if geometry == "mixed":
        first, second = unit.unbind(dim=-2)
        plus = _complex_product(first, second)
        minus = _complex_product(first, _complex_conjugate(second))
        characters = torch.stack((plus, minus), dim=-2)
    else:
        characters = _complex_product(unit, unit)
    if order == 2:
        characters = _complex_product(characters, characters)
    bounded = parameters.unflatten(-1, (2, 2)).tanh()
    bounded = bounded * (1 + bounded.square().sum(dim=-1, keepdim=True)).rsqrt()
    center = direction * (GAIN_CAP * gate * profile)[..., None, None] * bounded
    offset = _complex_product(_complex_conjugate(center), characters)
    real, imaginary = offset.unbind(dim=-1)
    power = offset.square().sum(dim=-1)
    denominator_change = 2 * real + power
    normalized = (1 + denominator_change).rsqrt()
    cosine, sine = (1 + real) * normalized, -imaginary * normalized
    if order == 2:
        cosine = ((1 + cosine) * 0.5).sqrt()
        sine = sine / (2 * cosine)
    half_phases = torch.stack((cosine, sine), dim=-1)
    if geometry == "mixed":
        plus, minus = half_phases.unbind(dim=-2)
        first = _complex_product(plus, minus)
        second = _complex_product(plus, _complex_conjugate(minus))
        directions = torch.stack((first, second), dim=-2)
    else:
        directions = half_phases
    logdet = torch.log1p(-power) - torch.log1p(denominator_change)
    return rotation_displacement(planes, directions), logdet.sum(dim=-1)


def disk_rotation_displacement(values, parameters, gate, direction):
    planes, squared_radius, profile = guarded_companion_planes(values)
    intercept, slope = parameters.unflatten(-1, (2, 2)).tanh().unbind(dim=-1)
    angle = direction * 0.55 * (gate * profile)[..., None] * (intercept + squared_radius * slope)
    directions = torch.stack((angle.cos(), angle.sin()), dim=-1)
    return rotation_displacement(planes, directions), torch.zeros_like(gate)


class CompanionCharacterTransport(BallCompanionTransport):
    def __init__(self, features, geometry="mixed", order=1, **settings):
        super().__init__(features, **settings)
        if self.band_width != 4 or geometry not in ("mixed", "independent", "rotation") or order not in (1, 2):
            raise ValueError("choose width-four bands and mixed, independent or rotation geometry")
        self.geometry = geometry
        self.order = order

    def _companion_action(self, values, parameters, gate, direction):
        if self.geometry == "rotation":
            return disk_rotation_displacement(values, parameters, gate, direction)
        return companion_character_displacement(values, parameters, gate, direction, self.geometry, self.order)
