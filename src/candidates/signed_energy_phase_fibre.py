import math

import torch

from src.candidates.large_motion import large_motion_transport
from src.candidates.monomial_fibre import _complex_product, _conjugate, _step


def _weighted_geometry(pairs):
    scale = pairs.detach().abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1)
    reduced = pairs / scale
    squares = reduced.square().sum(dim=-1)
    norm_sq = squares.sum(dim=-1)
    scale = scale.squeeze(-1).squeeze(-1)
    reciprocal = scale.reciprocal()
    compact = norm_sq + reciprocal.square()
    gate = norm_sq / compact
    damping = gate * reciprocal * compact.rsqrt()
    log_energy = torch.where(scale == 1, norm_sq.log1p(), 2 * scale.log() + compact.log())
    share = squares[..., 0] / torch.where(norm_sq > 0, norm_sq, 1)
    phase_window = _step((share - .08) / .14) * _step((.92 - share) / .14)
    eligible = (phase_window > 0)[..., None, None]
    placeholder = torch.stack((torch.ones_like(reduced[..., 0]), torch.zeros_like(reduced[..., 0])), dim=-1)
    active = torch.where(eligible, reduced, placeholder)
    anchors = active * active.square().sum(dim=-1, keepdim=True).rsqrt()
    first, second = anchors.unbind(dim=-2)
    phase = _complex_product(_complex_product(first, first), _conjugate(second))
    signed = (gate * phase_window)[..., None] * phase
    return share, phase_window, damping, log_energy, first, signed


def _weighted_remote(signed, log_energy, frequency, affinity, value_kind):
    count = signed.shape[-2]
    if count == 1:
        return torch.zeros_like(signed)
    x = frequency * log_energy
    carriers = torch.stack((x.cos(), x.sin()), dim=-1)
    if value_kind == "axis":
        signed = _complex_product(signed, signed)
    weighted = signed / (count - 1)
    numerator = weighted.sum(dim=-2, keepdim=True) - weighted
    denominator = 1.
    if affinity:
        numerator = numerator + affinity * (carriers @ (carriers.mT @ weighted) - weighted)
        normalization = carriers @ carriers.sum(dim=-2, keepdim=True).mT - 1
        denominator = 1. + (affinity / (count - 1)) * normalization
    return numerator / denominator


def _plane_update(value, scale_change, sine, cosine_change):
    perpendicular = torch.stack((-value[..., 1], value[..., 0]), dim=-1)
    rotation = cosine_change[..., None] * value + sine[..., None] * perpendicular
    return value + (scale_change[..., None] * value + (1 + scale_change)[..., None] * rotation)


def signed_energy_phase_fibre(pairs, direction, *, frequency=1., affinity=.8, radial_gain=.52, angular_gain=.63,
                              value_kind="signed"):
    if pairs.ndim < 3 or pairs.shape[-2:] != (2, 2) or pairs.shape[-3] == 0:
        raise ValueError("use a nonempty array of ordered pair planes with final dimensions (pair, 2, 2)")
    if direction not in (1, -1) or value_kind not in ("signed", "axis"):
        raise ValueError("use direction ±1 and signed or axis remote values")
    if not (math.isfinite(frequency) and 0 <= affinity < 1 and abs(radial_gain) < 1 and abs(angular_gain) < 1):
        raise ValueError("use finite frequency, affinity in [0,1), and gain magnitudes below one")
    share, phase_window, damping, log_energy, anchor, signed = _weighted_geometry(pairs)
    remote = _weighted_remote(signed, log_energy, frequency, affinity, value_kind)
    centered = (share - .5) / .25
    shift, radial_logdet = large_motion_transport(centered, radial_gain * damping * remote[..., 0], direction)
    increment = .25 * shift
    safe_share = share.clamp(.25, .75)
    scale_z = (.5 * (increment / safe_share).log1p()).expm1()
    scale_w = (.5 * (-increment / (1 - safe_share)).log1p()).expm1()
    angular_center = (direction * angular_gain * damping * phase_window)[..., None] * remote
    product = _complex_product(angular_center, _conjugate(anchor))
    real, imaginary = product.unbind(dim=-1)
    squared = product.square().sum(dim=-1)
    denominator_change = 2 * real + squared
    denominator = 1 + denominator_change
    sine = 2 * (1 + real) * imaginary / denominator
    cosine_change = -2 * imaginary.square() / denominator
    angular_logdet = torch.log1p(-squared) - torch.log1p(denominator_change)
    z, w = pairs.unbind(dim=-2)
    z = _plane_update(z, scale_z, sine, cosine_change)
    w = _plane_update(w, scale_w, 2 * (1 + cosine_change) * sine, -2 * sine.square())
    return torch.stack((z, w), dim=-2), radial_logdet + angular_logdet
