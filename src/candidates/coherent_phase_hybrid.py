import math

import torch
from torch import nn

from src.candidates.coherent_mean_detail import ROOT_HALF, _angle_increment, _detail_geometry
from src.candidates.coherent_phase_anisotropic import _anisotropic_detail_change, _rotation_increment
from src.candidates.coherent_phase_window import CoherentPhaseWindowTransport, _perpendicular
from src.candidates.large_motion import large_motion_transport
from src.candidates.monomial_fibre import _complex_product, _conjugate
from src.candidates.signed_polar_context import _soft_plane


def _isotropic_change(values, compact, inverse, strength, direction):
    if direction == -1:
        coefficient = 1 + strength * inverse
        discriminant = coefficient.square() - 4 * strength * inverse * compact
        compact = 2 * compact / (coefficient + discriminant.sqrt())
        inverse = inverse / (1 - strength * compact * inverse)
    log_change = (strength * inverse).log1p()
    displacement = values * (.5 * direction * log_change).expm1()[..., None]
    logdet = direction * (strength * inverse.square()).log1p()
    return displacement, logdet, direction * strength * compact


def _even_angle_change(values, center, direction):
    softened, damping = _soft_plane(values)
    squared = _complex_product(softened, softened)
    product = (direction * damping)[..., None] * _complex_product(center, _conjugate(squared))
    real, imaginary = product.unbind(dim=-1)
    modulus = real.square() + imaginary.square()
    change = 2 * real + modulus
    normalization = (1 + change).rsqrt()
    sine = imaginary * normalization
    cosine = (1 + real) * normalization
    cosine_change = -sine.square() / (1 + cosine)
    displacement = cosine_change[..., None] * values + sine[..., None] * _perpendicular(values)
    return displacement, torch.log1p(-modulus) - torch.log1p(change)


def _antipodal_change(values, contrast, axis, direction, mode):
    if mode == "radial":
        return _anisotropic_detail_change(values, torch.stack((contrast, -contrast), dim=-1), axis, direction)
    phase = 2 * axis
    center = contrast[..., None] * torch.stack((phase.cos(), phase.sin()), dim=-1)
    change, logdet = _even_angle_change(values, center, direction)
    return change, logdet, torch.zeros_like(contrast)


def _hybrid_detail_change(values, compact, inverse, softened, radius_strength, center, contrast, axis, direction, mode):
    if direction == 1:
        radius_change, radius_ld, radius_energy_change = _isotropic_change(
            values, compact, inverse, radius_strength, 1)
        radial = values + radius_change
        anti_change, anti_ld, anti_energy_change = _antipodal_change(radial, contrast, axis, 1, mode)
        intermediate = radial + anti_change
        angular_change, angular_ld = _angle_increment(intermediate, center, _detail_geometry(intermediate)[2], 1)
    else:
        angular_change, angular_ld = _angle_increment(values, center, softened, -1)
        preangle = values + angular_change
        anti_change, anti_ld, anti_energy_change = _antipodal_change(preangle, contrast, axis, -1, mode)
        radial = preangle + anti_change
        radial_compact, radial_inverse, _ = _detail_geometry(radial)
        radius_change, radius_ld, radius_energy_change = _isotropic_change(
            radial, radial_compact, radial_inverse, radius_strength, -1)
    return (radius_change + anti_change + angular_change, radius_ld + anti_ld + angular_ld,
            radius_energy_change + anti_energy_change)


def hybrid_detail_transport(values, radius_strength, center, contrast, axis, direction, *, antipodal="circular"):
    if values.shape[-1] != 2 or center.shape[-1] != 2 or direction not in (1, -1):
        raise ValueError("use real planes with a two-coordinate circle center and direction ±1")
    if antipodal not in ("circular", "radial"):
        raise ValueError("use circular or radial antipodal transport")
    compact, inverse, softened = _detail_geometry(values)
    change, logdet, _ = _hybrid_detail_change(values, compact, inverse, softened, radius_strength, center,
                                             contrast, axis, direction, antipodal)
    return values + change, logdet


class CoherentHybridPhaseWindowTransport(CoherentPhaseWindowTransport):
    def __init__(self, *, anisotropy_limit=.45, axis_limit=math.pi / 2, independent_axes=False,
                 antipodal="circular", **kwargs):
        super().__init__(**kwargs)
        if not (0 <= anisotropy_limit < 1 and 0 <= axis_limit < math.inf and isinstance(independent_axes, bool)):
            raise ValueError("use bounded anisotropy, a finite axis limit and a Boolean readout choice")
        if antipodal not in ("circular", "radial"):
            raise ValueError("use circular or radial antipodal transport")
        self.anisotropy_limit, self.axis_limit = anisotropy_limit, axis_limit
        self.independent_axes, self.antipodal = independent_axes, antipodal
        if independent_axes:
            self.local = nn.Linear(7, 6)
            self.remote = nn.Linear(self.heads * self.width, 6, bias=False)
            nn.init.zeros_(self.local.weight)
            nn.init.zeros_(self.local.bias)
            nn.init.zeros_(self.remote.weight)

    def _pair_updates(self, z, w, direction):
        if self.anisotropy_limit == 0 and not self.independent_axes:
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
        center = self.angular_limit * parameters[..., 2:4] if self.detail_angle else torch.zeros_like(
            parameters[..., 2:4])
        contrast_code = parameters[..., 4] if self.independent_axes else parameters[..., 0]
        axis_code = parameters[..., 5] if self.independent_axes else 2 * signature[..., 0] * signature[..., 1]
        detail_change, detail_logdet, energy_change = _hybrid_detail_change(
            detail, compact, inverse, softened, self.radial_limit * parameters[..., 1], center,
            self.anisotropy_limit * contrast_code, self.axis_limit * axis_code, direction, self.antipodal)
        output_inverse = inverse / (1 + energy_change * inverse)
        phase = self.phase_strength * window * energy_change * inverse * output_inverse
        mean_change = mean_scale_change[..., None] * mean + (1 + mean_scale_change)[..., None] * _rotation_increment(mean, phase)
        detail_change = detail_unit * detail_change
        return (z + ROOT_HALF * (mean_change + detail_change), w + ROOT_HALF * (mean_change - detail_change),
                mean_logdet + detail_logdet)
