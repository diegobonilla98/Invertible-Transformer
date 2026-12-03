import math

import torch

from src.candidates.ball_companion_transport import BallCompanionTransport
from src.candidates.overlap_cycle_phase import _complex_conjugate, _complex_product


DEFAULT_CHARACTERS = ((2, 5), (3, 4))


def _power(value, exponent):
    if exponent == 1:
        return value
    half = _power(value, exponent // 2)
    squared = _complex_product(half, half)
    return _complex_product(squared, value) if exponent % 2 else squared


def _geometry(values, inner, outer, softener):
    planes = values.unflatten(-1, (2, 2))
    eligible = (planes.detach().abs() <= outer[..., None]).all(dim=(-2, -1), keepdim=True)
    safe = torch.where(eligible, planes, 0)
    normalized = safe / outer[..., None]
    squared = normalized.square().sum(dim=-1)
    ramp = ((1 - squared) / (1 - (inner / outer).square())).clamp(0, 1)
    profile = ramp.square() * (3 - 2 * ramp)
    profile = profile[..., 0] * profile[..., 1] * eligible[..., 0, 0]
    range_limit = torch.finfo(values.dtype).max
    effective_softening = min(max(softener, 2 * range_limit**(-1 / 3)), 0.5 * math.sqrt(range_limit))
    directions = normalized * (squared + effective_softening**2).rsqrt()[..., None]
    return safe, directions, profile


def _check_settings(characters, inner, outer, softener, limit, mode):
    if (len(characters) != 2 or any(len(row) != 2 for row in characters)
            or any(not isinstance(order, int) or order < 2 for row in characters for order in row)):
        raise ValueError("use two two-plane characters with integer exponents at least two")
    if tuple(characters[0]) == tuple(characters[1]) or sum(characters[0]) != sum(characters[1]):
        raise ValueError("use distinct characters with equal total order")
    if len(inner) != 2 or len(outer) != 2 or not all(0 < a < b <= 1 for a, b in zip(inner, outer)):
        raise ValueError("each plane needs a positive inner radius and a larger outer radius at most one")
    if not (0 < softener < math.inf and 0 < limit < 1 and mode in ("interference", "independent")):
        raise ValueError("use positive softening, a cap in (0, 1), and a supported quotient law")


def _harmonic_displacement(values, parameters, gate, direction, characters, inner, outer, softener, limit, mode):
    planes, phase, profile = _geometry(values, inner, outer, softener)
    first, second = phase.unbind(dim=-2)
    (m, n), (p, q) = characters
    char_first = _complex_product(_power(first, m), _power(second, n))
    char_second = _complex_product(_power(first, p), _power(second, q))
    chars = torch.stack((char_first, char_second), dim=-2)
    parameters = parameters.unflatten(-1, (2, 2)).tanh()
    parameters = parameters * (1 + parameters.square().sum(dim=-1, keepdim=True)).rsqrt()
    centers = (direction * limit * 0.5 * gate * profile)[..., None, None] * parameters
    offset = _complex_product(_complex_conjugate(centers), chars)
    if mode == "interference":
        real, imaginary = offset.sum(dim=-2).unbind(dim=-1)
        angle = (-2 / (m + n)) * torch.atan2(imaginary, 1 + real)
        angles = angle[..., None]
        power = real.square() + imaginary.square()
        determinant = torch.log1p(-power) - torch.log1p(2 * real + power)
    else:
        real, imaginary = offset.unbind(dim=-1)
        first_angle, second_angle = (-2 * torch.atan2(imaginary, 1 + real)).unbind(dim=-1)
        inverse_det = 1 / (m * q - n * p)
        angles = inverse_det * torch.stack((q * first_angle - n * second_angle,
                                            m * second_angle - p * first_angle), dim=-1)
        power = real.square() + imaginary.square()
        determinant = (torch.log1p(-power) - torch.log1p(2 * real + power)).sum(dim=-1)
    sine = angles.sin()
    cosine_change = -2 * (0.5 * angles).sin().square()
    real, imaginary = planes.unbind(dim=-1)
    displacement = torch.stack((cosine_change * real - sine * imaginary,
                                sine * real + cosine_change * imaginary), dim=-1).flatten(-2)
    return displacement, determinant


def mixed_companion_harmonic_displacement(
    values, parameters, gate, direction, *, characters=DEFAULT_CHARACTERS, inner=(0.8, 0.8), outer=(1., 1.),
    softener=0.12, limit=0.74, mode="interference",
):
    if values.shape[-1] != 4 or parameters.shape[-1] != 4 or direction not in (1, -1):
        raise ValueError("use a four-coordinate companion, four real center parameters, and direction ±1")
    _check_settings(characters, inner, outer, softener, limit, mode)
    return _harmonic_displacement(
        values, parameters, gate.clamp(0, 1), direction, characters, values.new_tensor(inner), values.new_tensor(outer),
        softener, limit, mode,
    )


class MixedCompanionHarmonicTransport(BallCompanionTransport):
    def __init__(
        self, features, *, characters=DEFAULT_CHARACTERS, inner=(0.8, 0.8), outer=(1., 1.),
        softener=0.12, limit=0.74, harmonic_mode="interference", **settings,
    ):
        super().__init__(features, **settings)
        if self.band_width != 4:
            raise ValueError("the mixed companion needs width-four feature bands")
        _check_settings(characters, inner, outer, softener, limit, harmonic_mode)
        self.characters = tuple(map(tuple, characters))
        self.register_buffer("phase_inner", torch.tensor(inner, dtype=torch.float64), persistent=False)
        self.register_buffer("phase_outer", torch.tensor(outer, dtype=torch.float64), persistent=False)
        self.phase_softener, self.phase_limit, self.harmonic_mode = softener, limit, harmonic_mode

    def _companion_action(self, values, parameters, gate, direction):
        return _harmonic_displacement(
            values, parameters, gate, direction, self.characters, self.phase_inner.to(values),
            self.phase_outer.to(values), self.phase_softener, self.phase_limit, self.harmonic_mode,
        )
