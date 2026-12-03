import math

import torch

from src.candidates.ball_companion_transport import BallCompanionTransport
from src.candidates.joint_angular import _local_logdet, _scale_change


def _validate(width, scale_limit, shift_limit):
    if not (0 < width < math.inf and 0 < scale_limit < 1 and
            0 <= shift_limit and width * scale_limit + shift_limit < 1):
        raise ValueError("use positive width, scale limit in (0, 1), and shift limit plus width times scale below one")


def _compactified_axis(values, axis, scale, shift, direction, width):
    eligible = (values.detach().abs() <= 1).all(dim=-1, keepdim=True)
    safe = torch.where(eligible, values, 0)
    raw_mass = 1 - safe.square().sum(dim=-1, keepdim=True)
    active = eligible & (raw_mass > 0)
    mass = torch.where(active, raw_mass, 1)
    safe = torch.where(active, safe, 0)
    projection = (safe * axis).sum(dim=-1, keepdim=True)
    transverse = safe - projection * axis
    mass_squared = mass.square()
    attenuation = mass_squared / (mass_squared + transverse.square().sum(dim=-1, keepdim=True))
    scale = attenuation * scale[..., None]
    shift = attenuation * shift[..., None]
    central = width * mass
    coefficient = scale * mass
    if direction == -1:
        shifted = projection - shift * mass
        absolute = shifted.abs()
        linear = 2 * central + coefficient
        radical = (linear.square() + 4 * absolute * (absolute + 2 * central)).sqrt()
        original = 2 * shifted * (absolute + 2 * central) / (linear + radical)
    else:
        original = projection
    baseline = original.abs() + central
    root = (baseline.square() + coefficient * original.abs()).sqrt()
    axial_change = scale * original / (root + baseline)
    raw_offset = direction * (axial_change + shift)
    offset = mass * raw_offset * axis
    delta = _scale_change(safe, offset, mass.squeeze(-1))
    factor = 1 + delta[..., None]
    spherical_correction = (offset - delta[..., None] * safe) / factor
    axial_logdet = 0.5 * direction * torch.log1p(
        (central * coefficient + 0.25 * coefficient.square()) / root.square()
    )
    logdet = _local_logdet(delta, mass.squeeze(-1), (mass / factor).squeeze(-1), values.shape[-1])
    logdet = logdet + axial_logdet.squeeze(-1)
    return torch.where(active, spherical_correction, 0), torch.where(active.squeeze(-1), logdet, 0)


def compactified_context_displacement(
    values, axis, scale, shift, direction, *, width=0.7,
):
    if values.shape[-1] < 2 or axis.shape[-1] != values.shape[-1] or direction not in (1, -1):
        raise ValueError("use a matching unit axis, at least two companion coordinates, and direction ±1")
    if not 0 < width < math.inf:
        raise ValueError("the characteristic width must be positive and finite")
    return _compactified_axis(values, axis, scale, shift, direction, width)


class CompactifiedContextTransport(BallCompanionTransport):
    def __init__(self, features, *, axial_width=0.7, axial_scale=0.6, axial_shift=0.4, **settings):
        super().__init__(features, **settings)
        if self.band_width != 4:
            raise ValueError("the contextual axis uses four-dimensional companion bands")
        _validate(axial_width, axial_scale, axial_shift)
        self.axial_width, self.axial_scale, self.axial_shift = axial_width, axial_scale, axial_shift

    def _companion_action(self, values, parameters, gate, direction):
        radial, translation, first, second = parameters.tanh().unbind(dim=-1)
        axis = torch.stack((torch.ones_like(first), first, second, first * second), dim=-1)
        axis = axis * ((1 + first.square()) * (1 + second.square())).rsqrt()[..., None]
        scale = (2 * self.axial_width * self.axial_scale) * gate * radial
        shift = self.axial_shift * gate * translation
        return _compactified_axis(values, axis, scale, shift, direction, self.axial_width)
