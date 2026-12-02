import math

import torch

from src.evaluators.context_phase_teacher import _inputs
from src.evaluators.phase_teacher import _stable_coordinates


STRENGTH = 1.85
LENGTH_SCALES = (0.37, 0.73)


def _validate(x, strength, length_scales):
    if x.ndim < 2 or x.shape[-2] < 2 or x.shape[-1] < 2 or x.shape[-1] % 2:
        raise ValueError("the phase teacher requires at least two tokens and positive even features")
    if not 0 < strength < 2:
        raise ValueError("strength must be strictly between zero and two")
    if len(length_scales) != 2 or any(not math.isfinite(scale) or scale <= 0 for scale in length_scales):
        raise ValueError("both distance length scales must be finite and positive")


def _gains(active_radius, source_radius, strength, length_scales):
    edges = active_radius.shape[-2]
    if edges == 1:
        return torch.zeros_like(active_radius)
    second = 1 % active_radius.shape[-1]
    query = torch.stack((5.2 * (active_radius[..., 0] - 0.50),
                         3.9 * (active_radius[..., second] - 0.48)), dim=-1).tanh()
    key = torch.stack((4.8 * (source_radius[..., 0] - 0.54),
                       4.3 * (source_radius[..., second] - 0.51)), dim=-1).tanh()
    difference = (query.unsqueeze(-2) - key.unsqueeze(-3)) / active_radius.new_tensor(length_scales)
    unnormalized = (1 + difference.square().sum(dim=-1)).reciprocal()
    self_edge = torch.eye(edges, dtype=torch.bool, device=active_radius.device)
    unnormalized = unnormalized.masked_fill(self_edge, 0)
    weights = unnormalized / unnormalized.sum(dim=-1, keepdim=True)
    values = torch.tanh(4.5 * (active_radius.roll(shifts=1, dims=-1) - 0.545))
    return strength * torch.tanh(2.6 * (weights @ values))


def inverse_quadratic_gains(x, strength=STRENGTH, length_scales=LENGTH_SCALES):
    _validate(x, strength, length_scales)
    values = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    _, source, active = _inputs(values)
    _, _, active_radius, _ = _stable_coordinates(active)
    _, _, source_radius, _ = _stable_coordinates(source)
    return _gains(active_radius, source_radius, strength, length_scales)


def _transform(inputs, sign, strength, length_scales):
    _validate(inputs, strength, length_scales)
    dtype = inputs.dtype
    x = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
    frozen, source, active = _inputs(x)
    normalized_source, _, source_radius, _ = _stable_coordinates(source)
    _, rational_active, active_radius, active_unit = _stable_coordinates(active)
    coefficients = sign * _gains(active_radius, source_radius, strength, length_scales)
    parameter = coefficients * torch.view_as_complex(normalized_source.contiguous())
    rational = torch.view_as_complex(rational_active.contiguous())
    z = torch.view_as_complex(active.contiguous())
    offset = parameter.conj() * rational
    mapped = (z + parameter * active_radius) / (1 + offset)
    logdet = torch.log1p(-parameter.abs().square() * active_radius * active_unit)
    logdet = logdet - torch.log1p(2 * offset.real + offset.abs().square())
    output = torch.cat((frozen, torch.view_as_real(mapped).flatten(-2)), dim=-2)
    return output.to(dtype), logdet.sum(dim=(-2, -1))


def inverse_quadratic_phase_forward(x, strength=STRENGTH, length_scales=LENGTH_SCALES):
    return _transform(x, 1, strength, length_scales)


def inverse_quadratic_phase_inverse(y, strength=STRENGTH, length_scales=LENGTH_SCALES):
    return _transform(y, -1, strength, length_scales)
